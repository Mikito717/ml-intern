import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agent.tools.reasoning_search import reasoning_search_handler, is_safe_path


def test_is_safe_path_local():
    # Test path safety check in local mode
    assert is_safe_path("agent/config.py", local_mode=True)
    assert is_safe_path("/home/m-kurahara/ml-intern/agent/config.py", local_mode=True)
    # Outside workspace should be rejected
    assert not is_safe_path("/etc/passwd", local_mode=True)
    assert not is_safe_path("../other_dir/config.py", local_mode=True)


def test_is_safe_path_sandbox():
    # Test path safety check in sandbox mode
    assert is_safe_path("agent/config.py", local_mode=False)
    assert is_safe_path("/app/agent/config.py", local_mode=False)
    # Outside sandbox root should be rejected
    assert not is_safe_path("/etc/passwd", local_mode=False)
    assert not is_safe_path("/home/user/something", local_mode=False)


@pytest.mark.asyncio
async def test_reasoning_search_disabled():
    # Test that handler returns immediately if disabled
    config = MagicMock()
    config.reasoning_search_enabled = False

    session = MagicMock()
    session.config = config

    report, ok = await reasoning_search_handler({"task": "Test task"}, session=session)
    assert not ok
    assert "currently disabled in configuration" in report


@pytest.mark.asyncio
async def test_reasoning_search_generation_and_fallback():
    # Test generating candidates and using LLM judge when test_command is absent
    config = MagicMock()
    config.reasoning_search_enabled = True
    config.reasoning_search_n_candidates = 2
    config.reasoning_search_timeout = 10
    config.reasoning_search_token_budget = 1000
    config.model_name = "test-model"

    session = MagicMock()
    session.config = config
    session.local_mode = True
    session.effective_effort_for.return_value = "low"
    session.hf_token = "fake-token"

    mock_candidates_resp = MagicMock()
    mock_candidates_resp.choices = [MagicMock()]
    mock_candidates_resp.choices[0].message.content = json.dumps(
        {
            "candidates": [
                {"explanation": "Plan A", "content": "Code A"},
                {"explanation": "Plan B", "content": "Code B"},
            ]
        }
    )
    mock_candidates_resp.choices[0].finish_reason = "stop"
    mock_candidates_resp.usage = MagicMock()
    mock_candidates_resp.usage.total_tokens = 100

    mock_judge_resp = MagicMock()
    mock_judge_resp.choices = [MagicMock()]
    mock_judge_resp.choices[0].message.content = json.dumps(
        {
            "scores": [
                {"index": 0, "score": 0.9, "reasoning": "Good Plan A"},
                {"index": 1, "score": 0.4, "reasoning": "Weak Plan B"},
            ]
        }
    )
    mock_judge_resp.choices[0].finish_reason = "stop"
    mock_judge_resp.usage = MagicMock()
    mock_judge_resp.usage.total_tokens = 150

    with (
        patch("agent.tools.reasoning_search.acompletion") as mock_acompletion,
        patch(
            "agent.tools.reasoning_search.telemetry.record_llm_call",
            new_callable=AsyncMock,
        ) as mock_record,
        patch(
            "agent.tools.reasoning_search.maybe_pause_yolo_after_spend",
            new_callable=AsyncMock,
        ) as mock_yolo,
    ):
        mock_acompletion.side_effect = [mock_candidates_resp, mock_judge_resp]
        mock_record.return_value = {"cost_usd": 0.001}
        mock_yolo.return_value = False

        arguments = {"task": "Find SOTA for image classification", "n_candidates": 2}
        report, ok = await reasoning_search_handler(arguments, session=session)

        assert ok
        assert "Tree-of-Thought Search Report" in report
        assert "Plan A" in report
        assert "Plan B" in report
        assert "Good Plan A" in report
        assert "0.90" in report
        assert "0.40" in report
        assert mock_acompletion.call_count == 2


@pytest.mark.asyncio
async def test_reasoning_search_sandbox_scoring():
    # Test sandbox-first evaluation with test_command and file_path
    config = MagicMock()
    config.reasoning_search_enabled = True
    config.reasoning_search_n_candidates = 2
    config.reasoning_search_timeout = 10
    config.reasoning_search_token_budget = 1000
    config.model_name = "test-model"

    session = MagicMock()
    session.config = config
    session.local_mode = True
    session.effective_effort_for.return_value = "low"
    session.hf_token = "fake-token"

    mock_candidates_resp = MagicMock()
    mock_candidates_resp.choices = [MagicMock()]
    mock_candidates_resp.choices[0].message.content = json.dumps(
        {
            "candidates": [
                {
                    "explanation": "Fix division by zero",
                    "old_str": "val = x / y",
                    "new_str": "val = x / y if y != 0 else 0",
                },
                {
                    "explanation": "Wrong approach",
                    "old_str": "val = x / y",
                    "new_str": "val = x",
                },
            ]
        }
    )
    mock_candidates_resp.choices[0].finish_reason = "stop"
    mock_candidates_resp.usage = MagicMock()
    mock_candidates_resp.usage.total_tokens = 100

    mock_judge_resp = MagicMock()
    mock_judge_resp.choices = [MagicMock()]
    mock_judge_resp.choices[0].message.content = json.dumps(
        {
            "scores": [
                {"index": 0, "score": 1.0, "reasoning": "Correct fix"},
                {"index": 1, "score": 0.2, "reasoning": "Incorrect logic"},
            ]
        }
    )
    mock_judge_resp.choices[0].finish_reason = "stop"
    mock_judge_resp.usage = MagicMock()
    mock_judge_resp.usage.total_tokens = 150

    with (
        patch("agent.tools.reasoning_search.acompletion") as mock_acompletion,
        patch(
            "agent.tools.reasoning_search.telemetry.record_llm_call",
            new_callable=AsyncMock,
        ) as mock_record,
        patch(
            "agent.tools.reasoning_search.maybe_pause_yolo_after_spend",
            new_callable=AsyncMock,
        ) as mock_yolo,
        patch(
            "agent.tools.reasoning_search.read_raw_file", new_callable=AsyncMock
        ) as mock_read,
        patch(
            "agent.tools.reasoning_search.write_raw_file", new_callable=AsyncMock
        ) as mock_write,
        patch(
            "agent.tools.reasoning_search.run_evaluation_command",
            new_callable=AsyncMock,
        ) as mock_run,
    ):
        mock_acompletion.side_effect = [mock_candidates_resp, mock_judge_resp]
        mock_record.return_value = {"cost_usd": 0.001}
        mock_yolo.return_value = False

        mock_read.return_value = "def calculate(x, y):\n    val = x / y\n    return val"
        mock_run.side_effect = [(True, "All tests passed"), (False, "AssertionError")]

        arguments = {
            "task": "Fix division by zero",
            "file_path": "math_utils.py",
            "test_command": "pytest test_math.py",
            "n_candidates": 2,
        }
        report, ok = await reasoning_search_handler(arguments, session=session)

        assert ok
        assert "Tree-of-Thought Search Report" in report
        assert "11.00" in report  # 1.0 * 10 + 1.0 = 11.00
        assert "0.20" in report  # 0.0 * 10 + 0.2 = 0.20

        assert mock_write.call_count == 4
        mock_write.assert_any_call(
            session,
            "math_utils.py",
            "def calculate(x, y):\n    val = x / y\n    return val",
        )
