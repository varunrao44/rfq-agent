"""Offline tests for eval token usage capture."""

from types import SimpleNamespace

from eval_runner import _TokenCountCallback


def test_llm_output_usage_is_summed():
    callback = _TokenCountCallback()
    response = SimpleNamespace(
        llm_output={
            "token_usage": {
                "prompt_tokens": 125,
                "completion_tokens": 37,
            }
        },
        generations=[],
    )

    callback.on_llm_end(response)

    assert callback.totals() == (125, 37)


def test_ai_message_usage_metadata_is_summed():
    callback = _TokenCountCallback()
    message = SimpleNamespace(
        usage_metadata={
            "input_tokens": 210,
            "output_tokens": 54,
        }
    )
    generation = SimpleNamespace(
        generation_info={},
        usage_metadata=None,
        message=message,
    )
    response = SimpleNamespace(
        llm_output=None,
        generations=[[generation]],
    )

    callback.on_llm_end(response)

    assert callback.totals() == (210, 54)


def test_callback_without_usage_stays_unknown():
    callback = _TokenCountCallback()
    callback.on_llm_end(SimpleNamespace(llm_output=None, generations=[]))

    assert callback.totals() == (-1, -1)
