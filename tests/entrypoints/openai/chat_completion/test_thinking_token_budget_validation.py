# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError


@pytest.mark.parametrize("raw_value", [-2, 0.6, 10.5])
def test_chat_completion_request_rejects_invalid_thinking_token_budget(raw_value):
    with pytest.raises(VLLMValidationError, match="thinking_token_budget"):
        ChatCompletionRequest.model_validate(
            {
                "model": "qwen",
                "messages": [{"role": "user", "content": "hello"}],
                "thinking_token_budget": raw_value,
            }
        )


def test_chat_completion_request_accepts_valid_thinking_token_budget():
    request = ChatCompletionRequest.model_validate(
        {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking_token_budget": 10,
        }
    )
    assert request.thinking_token_budget == 10


@pytest.mark.parametrize("mode", ["per_block", "total"])
def test_openai_requests_forward_thinking_budget_mode(mode):
    budget = {"thinking_token_budget": 16, "thinking_budget_mode": mode}
    chat = ChatCompletionRequest(model="inkling", messages=[], **budget)
    completion = CompletionRequest(model="inkling", prompt="hello", **budget)
    response = ResponsesRequest(model="inkling", input="hello", **budget)

    for params in (
        chat.to_sampling_params(max_tokens=32, default_sampling_params={}),
        completion.to_sampling_params(max_tokens=32),
        response.to_sampling_params(default_max_tokens=32),
    ):
        assert params.thinking_budget_mode == mode
        assert params.thinking_token_budget == 16


@pytest.mark.parametrize(
    "request_type, inputs",
    [(ChatCompletionRequest, {"messages": []}), (CompletionRequest, {"prompt": "hi"})],
)
def test_beam_search_rejects_total_thinking_budget(request_type, inputs):
    request = request_type(
        model="inkling",
        thinking_token_budget=16,
        thinking_budget_mode="total",
        use_beam_search=True,
        **inputs,
    )
    with pytest.raises(VLLMValidationError, match="incompatible with beam search"):
        request.to_beam_search_params(max_tokens=32, default_sampling_params={})


def test_chat_completion_request_accepts_minus_one_as_unlimited():
    request = ChatCompletionRequest.model_validate(
        {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking_token_budget": -1,
        }
    )
    assert request.thinking_token_budget is None


@pytest.mark.parametrize("raw_value", [0.6, 3.14, -2])
def test_completion_request_rejects_invalid_thinking_token_budget(raw_value):
    with pytest.raises(VLLMValidationError, match="thinking_token_budget"):
        CompletionRequest.model_validate(
            {
                "model": "qwen",
                "prompt": "hello",
                "thinking_token_budget": raw_value,
            }
        )


def test_completion_request_accepts_valid_thinking_token_budget():
    request = CompletionRequest.model_validate(
        {
            "model": "qwen",
            "prompt": "hello",
            "thinking_token_budget": 5,
        }
    )
    assert request.thinking_token_budget == 5


def test_completion_request_accepts_minus_one_as_unlimited():
    request = CompletionRequest.model_validate(
        {
            "model": "qwen",
            "prompt": "hello",
            "thinking_token_budget": -1,
        }
    )
    assert request.thinking_token_budget is None
