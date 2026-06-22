import asyncio
import json
import logging
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

from litellm import Message, acompletion

from agent.core import telemetry
from agent.core.llm_params import _resolve_llm_params
from agent.core.prompt_caching import (
    router_session_id_for,
    with_prompt_cache_params,
    with_prompt_caching,
)
from agent.core.session import Event
from agent.core.yolo_budget import maybe_pause_yolo_after_spend

logger = logging.getLogger(__name__)


# TODO(security): Validate path traversal to ensure target files remain within workspace/sandbox roots.
def is_safe_path(path_str: str, local_mode: bool) -> bool:
    try:
        p = Path(path_str)
        if local_mode:
            # Workspace root on host
            workspace_root = Path("/home/m-kurahara/ml-intern").resolve()
            resolved = p.resolve()
            return resolved == workspace_root or workspace_root in resolved.parents
        else:
            # Sandbox workspace root is /app
            if not p.is_absolute():
                resolved = (Path("/app") / p).resolve()
            else:
                resolved = p.resolve()
            sandbox_root = Path("/app").resolve()
            return resolved == sandbox_root or sandbox_root in resolved.parents
    except Exception:
        return False


async def read_raw_file(session: Any, path: str) -> str:
    if not is_safe_path(path, session.local_mode):
        raise ValueError(f"Path traversal detected or path outside workspace: {path}")

    if session.local_mode:
        return Path(path).read_text(encoding="utf-8")
    else:
        sb = session.sandbox
        if not sb:
            raise RuntimeError("Sandbox is not active")
        result = await asyncio.to_thread(sb.read, path, limit=1000000)
        if not result.success:
            raise RuntimeError(f"Sandbox read failed for {path}: {result.error}")
        lines = []
        for line in result.output.split("\n"):
            parts = line.split("\t", 1)
            lines.append(parts[1] if len(parts) == 2 else line)
        return "\n".join(lines)


async def write_raw_file(session: Any, path: str, content: str) -> None:
    if not is_safe_path(path, session.local_mode):
        raise ValueError(f"Path traversal detected or path outside workspace: {path}")

    if session.local_mode:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        from agent.tools.local_tools import _atomic_write

        _atomic_write(p, content)
    else:
        sb = session.sandbox
        if not sb:
            raise RuntimeError("Sandbox is not active")
        result = await asyncio.to_thread(sb.write, path, content)
        if not result.success:
            raise RuntimeError(f"Sandbox write failed for {path}: {result.error}")


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    match = re.search(r"({.*})", text, re.DOTALL)
    if not match:
        try:
            return json.loads(text)
        except Exception:
            return None
    try:
        return json.loads(match.group(1))
    except Exception:
        try:
            cleaned = re.sub(r"```json\s*", "", text)
            cleaned = re.sub(r"\s*```", "", cleaned)
            return json.loads(cleaned.strip())
        except Exception:
            return None


async def run_evaluation_command(
    session: Any, test_command: str, timeout: int
) -> tuple[bool, str]:
    if session.local_mode:
        try:
            # TODO(security): Command execution. Verify command doesn't contain forbidden actions.
            result = await asyncio.to_thread(
                subprocess.run,
                test_command,
                shell=True,
                capture_output=True,
                text=True,
                cwd=".",
                timeout=timeout,
            )
            output = result.stdout + result.stderr
            return (result.returncode == 0), output
        except subprocess.TimeoutExpired:
            return False, f"Command timed out after {timeout}s"
        except Exception as e:
            return False, f"Execution failed: {e}"
    else:
        sb = session.sandbox
        if not sb:
            return False, "Sandbox is not active"
        try:
            from agent.core.hub_artifacts import (
                wrap_shell_command_with_hub_artifact_bootstrap,
            )

            wrapped_cmd = wrap_shell_command_with_hub_artifact_bootstrap(
                test_command, session
            )
            result = await asyncio.to_thread(
                sb.bash, wrapped_cmd, work_dir="/app", timeout=timeout
            )
            output = result.output or result.error or ""
            return result.success, output
        except Exception as e:
            return False, f"Sandbox execution failed: {e}"


# Tool Specification
REASONING_SEARCH_TOOL_SPEC = {
    "name": "reasoning_search",
    "description": (
        "Execute a Tree-of-Thought search (depth=1 / Best-of-N candidates) "
        "to solve hard decisions or resolve repeated failures.\n\n"
        "Generates N diverse candidate solutions, evaluates them using sandbox execution "
        "or an LLM-as-a-judge fallback, and selects the best candidate to return.\n\n"
        "This tool is automatically restricted/budget-capped to control costs."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "The description of the problem/decision to solve.",
            },
            "file_path": {
                "type": "string",
                "description": "Optional. The relative or absolute path of the target file to be modified/patched.",
            },
            "test_command": {
                "type": "string",
                "description": "Optional. The shell command to run to evaluate/test the candidates (e.g., 'pytest tests/test_metrics.py'). If provided, sandbox-first evaluation is used.",
            },
            "candidates": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional. A list of predefined candidate solution descriptions/plans/code patches to evaluate. If omitted, they are generated automatically.",
            },
            "n_candidates": {
                "type": "integer",
                "description": "Optional. The number of candidates to generate (2-5, default from config).",
            },
        },
        "required": ["task"],
    },
}


async def reasoning_search_handler(
    arguments: Dict[str, Any], session: Any = None
) -> tuple[str, bool]:
    if not session:
        return "No session available for reasoning search.", False

    # Check if reasoning_search is enabled in config
    if not getattr(session.config, "reasoning_search_enabled", False):
        return (
            "The reasoning_search tool is currently disabled in configuration.\n"
            "To enable it, set reasoning_search_enabled = true in your cli_agent_config.json.",
            False,
        )

    task = arguments.get("task", "")
    file_path = arguments.get("file_path")
    test_command = arguments.get("test_command")
    input_candidates = arguments.get("candidates")

    # Configuration options
    config_n = getattr(session.config, "reasoning_search_n_candidates", 3)
    n_candidates = arguments.get("n_candidates") or config_n
    n_candidates = max(2, min(n_candidates, 5))  # Clamp between 2 and 5

    timeout = getattr(session.config, "reasoning_search_timeout", 60)
    token_budget = getattr(session.config, "reasoning_search_token_budget", 4000)

    async def send_log(msg: str) -> None:
        try:
            await session.send_event(
                Event(
                    event_type="tool_log",
                    data={
                        "tool": "reasoning_search",
                        "log": msg,
                    },
                )
            )
        except Exception:
            pass

    await send_log("Initializing reasoning search...")

    file_content = None
    if file_path:
        try:
            file_content = await read_raw_file(session, file_path)
            await send_log(
                f"Loaded file {file_path} successfully ({len(file_content)} bytes)."
            )
        except Exception as e:
            return f"Failed to read file {file_path}: {e}", False

    # 1. Candidate generation
    candidates = []
    if input_candidates:
        await send_log("Using user-provided candidates.")
        for item in input_candidates:
            if isinstance(item, str):
                candidates.append({"explanation": item, "content": item})
            elif isinstance(item, dict):
                candidates.append(item)
    else:
        await send_log(f"Generating {n_candidates} candidates using LLM...")

        main_model = session.config.model_name
        llm_params = _resolve_llm_params(
            main_model,
            getattr(session, "hf_token", None),
            reasoning_effort=session.effective_effort_for(main_model),
        )
        llm_params = with_prompt_cache_params(
            llm_params,
            session_id=router_session_id_for(session),
        )

        messages = [
            Message(
                role="system",
                content="You are a software engineer generating alternative candidate solutions for a programming task. You must return only valid JSON.",
            ),
        ]

        if file_path:
            user_content = (
                f"Task: {task}\n"
                f"File: {file_path}\n"
                f"Current Content of {file_path}:\n"
                f"```\n{file_content}\n```\n\n"
                f"Generate exactly {n_candidates} diverse candidate patches to solve the task.\n"
                f"Each candidate must be a distinct approach (e.g., different logic, handling edge cases differently).\n"
                f"Format the output as a JSON object containing a list of candidates:\n"
                f"{{\n"
                f'  "candidates": [\n'
                f"    {{\n"
                f'      "explanation": "Brief explanation of this approach.",\n'
                f'      "old_str": "Exact unique code block to replace. Must exist in the file exactly as written.",\n'
                f'      "new_str": "Replacement code block."\n'
                f"    }},\n"
                f"    ...\n"
                f"  ]\n"
                f"}}\n"
                f"Only return JSON."
            )
        else:
            user_content = (
                f"Task: {task}\n\n"
                f"Generate exactly {n_candidates} diverse candidate plans/solutions to solve the task.\n"
                f"Format the output as a JSON object containing a list of candidates:\n"
                f"{{\n"
                f'  "candidates": [\n'
                f"    {{\n"
                f'      "explanation": "Brief explanation of the plan.",\n'
                f'      "content": "The steps, details, or code snippet of the plan."\n'
                f"    }},\n"
                f"    ...\n"
                f"  ]\n"
                f"}}\n"
                f"Only return JSON."
            )
        messages.append(Message(role="user", content=user_content))

        # Attempt call up to 2 times in case of JSON parse errors
        parsed_candidates = None
        for attempt in range(2):
            try:
                started_at = time.monotonic()
                cached_messages, _ = with_prompt_caching(messages, None, llm_params)
                response = await acompletion(
                    messages=cached_messages,
                    max_tokens=token_budget,
                    stream=False,
                    **llm_params,
                )
                try:
                    usage = await telemetry.record_llm_call(
                        session,
                        model=main_model,
                        response=response,
                        latency_ms=int((time.monotonic() - started_at) * 1000),
                        finish_reason=response.choices[0].finish_reason
                        if response.choices
                        else None,
                        kind="reasoning_search",
                    )
                    await maybe_pause_yolo_after_spend(
                        session,
                        spend_kind="reasoning_search",
                        observed_cost_usd=usage.get("cost_usd")
                        if isinstance(usage, dict)
                        else None,
                    )
                except Exception as telem_err:
                    logger.debug("reasoning search telemetry failed: %s", telem_err)

                content = response.choices[0].message.content or ""
                parsed = extract_json(content)
                if parsed and "candidates" in parsed:
                    parsed_candidates = parsed["candidates"]
                    break
            except Exception as e:
                logger.warning(
                    "Attempt %d to generate candidates failed: %s", attempt + 1, e
                )
                await send_log(f"Generation attempt {attempt + 1} failed. Retrying...")

        if not parsed_candidates:
            return (
                "Failed to generate candidates using LLM or parse valid candidate JSON.",
                False,
            )

        candidates = parsed_candidates

    # Candidate de-duplication
    seen = set()
    deduped_candidates = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        if file_path:
            key = (c.get("old_str", "").strip(), c.get("new_str", "").strip())
        else:
            key = (c.get("content", c.get("explanation", "")).strip(),)
        if key not in seen:
            seen.add(key)
            deduped_candidates.append(c)

    candidates = deduped_candidates
    if not candidates:
        return "No valid candidates left after de-duplication.", False

    await send_log(f"Evaluating {len(candidates)} candidates...")

    sandbox_scores = {}
    sandbox_details = {}

    # 2. Evaluation: Sandbox-first scoring
    if test_command:
        if not file_path:
            # We don't have a file to modify, but we can still run the command to see if it passes by default?
            # Or is sandbox evaluation unavailable for this scenario?
            # Normally sandbox-first scoring applies code patch and runs test command.
            # If no file_path, we just run the test_command as is for each candidate (maybe they are command commands?).
            # Let's run it.
            for idx, c in enumerate(candidates):
                await send_log(
                    f"Evaluating candidate {idx + 1}/{len(candidates)}: {c.get('explanation')}"
                )
                success, output = await run_evaluation_command(
                    session, test_command, timeout
                )
                sandbox_scores[idx] = 1.0 if success else 0.0
                sandbox_details[idx] = output
        else:
            # Evaluate patches sequentially to avoid workspace race conditions
            for idx, c in enumerate(candidates):
                await send_log(
                    f"Evaluating candidate {idx + 1}/{len(candidates)}: {c.get('explanation')}"
                )
                old_str = c.get("old_str")
                new_str = c.get("new_str")
                if not old_str or not new_str:
                    sandbox_scores[idx] = 0.0
                    sandbox_details[idx] = (
                        "Invalid old_str or new_str in candidate patch."
                    )
                    continue

                # Verify old_str exists in file_content
                if old_str not in file_content:
                    sandbox_scores[idx] = 0.0
                    sandbox_details[idx] = "old_str not found in the file content."
                    continue

                if file_content.count(old_str) > 1:
                    # Non-unique replacement target.
                    # We can try to replace all if user has replace_all in context or just replace the first one.
                    # Let's replace the first occurrence as default, but log a warning.
                    await send_log(
                        f"Warning: old_str is not unique (appears {file_content.count(old_str)} times). Replacing first occurrence."
                    )

                new_file_content = file_content.replace(old_str, new_str, 1)

                # Temporarily apply patch
                try:
                    await write_raw_file(session, file_path, new_file_content)
                except Exception as e:
                    sandbox_scores[idx] = 0.0
                    sandbox_details[idx] = f"Failed to apply patch to file: {e}"
                    continue

                # Run test command
                try:
                    success, output = await run_evaluation_command(
                        session, test_command, timeout
                    )
                    sandbox_scores[idx] = 1.0 if success else 0.0
                    sandbox_details[idx] = output
                except Exception as e:
                    sandbox_scores[idx] = 0.0
                    sandbox_details[idx] = f"Test command execution error: {e}"
                finally:
                    # Restore original content
                    try:
                        await write_raw_file(session, file_path, file_content)
                    except Exception as e:
                        logger.error("Failed to restore original file content: %s", e)
                        await send_log(
                            "CRITICAL: Failed to restore original file content after evaluation."
                        )

    # 3. LLM-as-a-judge scoring
    llm_scores = {}

    # We run LLM-as-a-judge if test_command is not provided (meaning sandbox evaluation is unavailable),
    # or if we want to break ties among candidates.
    run_llm_judge = (not test_command) or len(candidates) > 1

    if run_llm_judge:
        await send_log("Running LLM-as-a-judge scoring...")

        main_model = session.config.model_name
        llm_params = _resolve_llm_params(
            main_model,
            getattr(session, "hf_token", None),
            reasoning_effort=session.effective_effort_for(main_model),
        )
        llm_params = with_prompt_cache_params(
            llm_params,
            session_id=router_session_id_for(session),
        )

        candidates_str = ""
        for idx, c in enumerate(candidates):
            candidates_str += f"Candidate {idx}:\n"
            candidates_str += f"Explanation: {c.get('explanation', '')}\n"
            if file_path:
                candidates_str += f"Old code to replace:\n{c.get('old_str', '')}\n"
                candidates_str += f"New replacement code:\n{c.get('new_str', '')}\n"
            else:
                candidates_str += f"Content: {c.get('content', '')}\n"
            if idx in sandbox_details:
                # Include test run output in prompt for the judge
                outcome_str = (
                    "Passed test" if sandbox_scores.get(idx) == 1.0 else "Failed test"
                )
                candidates_str += f"Sandbox outcome: {outcome_str}\n"
                candidates_str += (
                    f"Sandbox execution output:\n{sandbox_details[idx][:2000]}\n"
                )
            candidates_str += "-" * 20 + "\n"

        judge_messages = [
            Message(
                role="system",
                content="You are an LLM judge evaluating candidate programming solutions. Return only valid JSON.",
            ),
            Message(
                role="user",
                content=(
                    f"Task: {task}\n"
                    f"Candidates:\n{candidates_str}\n\n"
                    f"Score each candidate from 0.0 (completely incorrect/bad) to 1.0 (perfect solution).\n"
                    f"Return the scores as a JSON object:\n"
                    f"{{\n"
                    f'  "scores": [\n'
                    f"    {{\n"
                    f'      "index": 0,\n'
                    f'      "score": 0.95,\n'
                    f'      "reasoning": "Explain why this candidate is good."\n'
                    f"    }},\n"
                    f"    ...\n"
                    f"  ]\n"
                    f"}}\n"
                    f"Only return JSON."
                ),
            ),
        ]

        parsed_scores = None
        for attempt in range(2):
            try:
                started_at = time.monotonic()
                cached_messages, _ = with_prompt_caching(
                    judge_messages, None, llm_params
                )
                response = await acompletion(
                    messages=cached_messages,
                    max_tokens=token_budget,
                    stream=False,
                    **llm_params,
                )
                try:
                    usage = await telemetry.record_llm_call(
                        session,
                        model=main_model,
                        response=response,
                        latency_ms=int((time.monotonic() - started_at) * 1000),
                        finish_reason=response.choices[0].finish_reason
                        if response.choices
                        else None,
                        kind="reasoning_search",
                    )
                    await maybe_pause_yolo_after_spend(
                        session,
                        spend_kind="reasoning_search",
                        observed_cost_usd=usage.get("cost_usd")
                        if isinstance(usage, dict)
                        else None,
                    )
                except Exception as telem_err:
                    logger.debug("reasoning search telemetry failed: %s", telem_err)

                content = response.choices[0].message.content or ""
                parsed = extract_json(content)
                if parsed and "scores" in parsed:
                    parsed_scores = parsed["scores"]
                    break
            except Exception as e:
                logger.warning("LLM judge attempt %d failed: %s", attempt + 1, e)

        if parsed_scores:
            for item in parsed_scores:
                idx = item.get("index")
                score = item.get("score", 0.0)
                reasoning = item.get("reasoning", "")
                if idx is not None:
                    llm_scores[idx] = (score, reasoning)

    # 4. Score assembly and selection
    scored_candidates = []
    for idx, c in enumerate(candidates):
        sandbox_score = sandbox_scores.get(idx, 0.0)
        llm_score, reasoning = llm_scores.get(
            idx, (0.5, "Default score assigned due to judge missing/failed.")
        )

        # Combined score formula prioritizing sandbox results
        if test_command:
            final_score = (sandbox_score * 10.0) + llm_score
        else:
            final_score = llm_score

        scored_candidates.append(
            {
                "index": idx,
                "candidate": c,
                "sandbox_score": sandbox_score,
                "llm_score": llm_score,
                "final_score": final_score,
                "reasoning": reasoning,
                "sandbox_output": sandbox_details.get(idx, ""),
            }
        )

    # Sort candidates by final score descending
    scored_candidates.sort(key=lambda x: x["final_score"], reverse=True)
    best_candidate_info = scored_candidates[0]
    best_candidate = best_candidate_info["candidate"]

    # Construct the final text report
    report = "### Tree-of-Thought Search Report\n\n"
    report += f"**Task**: {task}\n"
    if file_path:
        report += f"**Target File**: {file_path}\n"
    if test_command:
        report += f"**Sandbox Evaluation Command**: `{test_command}`\n"
    report += "\n---\n\n"

    report += "#### Selected Candidate\n"
    report += f"- **Explanation**: {best_candidate.get('explanation')}\n"
    if file_path:
        report += "- **Code Changes**:\n"
        report += f"  - *Old Block*:\n```python\n{best_candidate.get('old_str')}\n```\n"
        report += f"  - *New Block*:\n```python\n{best_candidate.get('new_str')}\n```\n"
    else:
        report += f"- **Content/Plan Details**:\n```\n{best_candidate.get('content', '')}\n```\n"
    report += f"- **Judge Reasoning**: {best_candidate_info['reasoning']}\n"
    report += f"- **Final Combined Score**: {best_candidate_info['final_score']:.2f}\n"
    if test_command:
        status_str = (
            "SUCCESS" if best_candidate_info["sandbox_score"] == 1.0 else "FAILED"
        )
        report += f"- **Sandbox Evaluation**: {status_str}\n"

    report += "\n---\n\n"
    report += "#### Summary of All Evaluated Candidates\n"
    for item in scored_candidates:
        c = item["candidate"]
        report += (
            f"- **Candidate {item['index']}** (Score: {item['final_score']:.2f}):\n"
        )
        report += f"  - *Approach*: {c.get('explanation')}\n"
        report += f"  - *Judge Score*: {item['llm_score']:.2f}\n"
        if test_command:
            status_str = (
                "Passed tests" if item["sandbox_score"] == 1.0 else "Failed tests"
            )
            report += f"  - *Sandbox*: {status_str}\n"
        report += f"  - *Reasoning*: {item['reasoning']}\n"

    report += "\n**IMPORTANT**: The selected candidate patch has NOT been applied permanently to your workspace. "
    report += "If you wish to apply it, please call the edit/write tool using the details above.\n"

    await send_log("Reasoning search complete.")
    return report, True
