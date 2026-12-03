# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, TokenizersBackend

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Model Runner V2 thinking budget tests",
        allow_module_level=True,
    )

from vllm.config import ModelConfig
from vllm.config.reasoning import ReasoningConfig
from vllm.renderers.inkling_encoding import (
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_THINKING,
    END_MESSAGE,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.states import RequestState

DEVICE = torch.device(current_platform.device_type)
START = 90
END = 91
END_A = 92
END_B = 93
END_SAMPLING = 94
TOOL_START = 95
VOCAB_SIZE = 128


class MockReasoningConfig:
    reasoning_start_token_ids = [START]
    reasoning_end_token_ids = [END]
    natural_reasoning_end_token_ids = [END]
    inkling_thinking_budget_tokens = None


class MockMultiTokenEndReasoningConfig(MockReasoningConfig):
    reasoning_end_token_ids = [END_A, END_B]
    natural_reasoning_end_token_ids = [END_A, END_B]


class MockDistinctEndReasoningConfig(MockReasoningConfig):
    reasoning_end_token_ids = [END_A, END_B]
    natural_reasoning_end_token_ids = [END]


def _make_req_states(tokens: list[int], prompt_len: int = 1) -> RequestState:
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=max(64, len(tokens) + 1),
        max_num_batched_tokens=16,
        num_speculative_steps=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    req_states.add_request(
        req_id="req",
        prompt_len=prompt_len,
        all_token_ids=tokens,
        num_computed_tokens=len(tokens),
        max_tokens=32,
    )
    req_states.apply_staged_writes()
    return req_states


def _apply(
    state: ThinkingBudgetState,
    logits: torch.Tensor,
    input_ids: list[int],
    local_pos: list[int],
) -> torch.Tensor:
    idx_mapping = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    expanded_idx_mapping = torch.tensor(
        [3] * len(input_ids), dtype=torch.int32, device=DEVICE
    )
    idx_mapping_np = idx_mapping.cpu().numpy()
    state.apply(
        logits,
        LogitsContext(
            expanded_idx_mapping=expanded_idx_mapping,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_local_pos=torch.tensor(
                local_pos, dtype=torch.int32, device=DEVICE
            ),
            input_ids=torch.tensor(input_ids, dtype=torch.int32, device=DEVICE),
            pos=torch.zeros(len(input_ids), dtype=torch.int32, device=DEVICE),
            seq_lens_upper_bound_np=np.full(1, len(input_ids), dtype=np.int64),
        ),
    )
    return logits.cpu()


def test_v2_thinking_budget_forces_end_after_budget_reached():
    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=1)
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.arange(VOCAB_SIZE, dtype=torch.float32, device=DEVICE).view(1, -1)
    expected = logits.cpu()
    out = _apply(state, logits, input_ids=[12], local_pos=[0])

    expected[0, END] = 1.0e9
    torch.testing.assert_close(out, expected)


def test_v2_thinking_budget_restores_masked_end_token():
    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=1)
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    logits[0, END] = -float("inf")
    out = _apply(state, logits, input_ids=[12], local_pos=[0])

    assert out[0, END] == pytest.approx(1.0e9)


def test_v2_thinking_budget_allows_tokens_before_budget():
    req_states = _make_req_states([1, START, 10, 11], prompt_len=1)
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = _apply(state, logits, input_ids=[11], local_pos=[0])

    assert torch.all(out == 0)


def test_v2_thinking_budget_continues_multi_token_end_marker():
    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=1)
    state = ThinkingBudgetState(req_states, MockMultiTokenEndReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((2, VOCAB_SIZE), device=DEVICE)
    out = _apply(
        state,
        logits,
        input_ids=[12, END_A],
        local_pos=[0, 1],
    )

    assert out[0, END_A] == pytest.approx(1.0e9)
    assert out[1, END_B] == pytest.approx(1.0e9)


def test_v2_thinking_budget_uses_distinct_forced_end_marker():
    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=1)
    state = ThinkingBudgetState(req_states, MockDistinctEndReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((2, VOCAB_SIZE), device=DEVICE)
    out = _apply(
        state,
        logits,
        input_ids=[12, END_A],
        local_pos=[0, 1],
    )

    assert out[0, END_A] == pytest.approx(1.0e9)
    assert out[1, END_B] == pytest.approx(1.0e9)


def test_v2_thinking_budget_stops_after_natural_end_marker():
    req_states = _make_req_states(
        [1, START, 10, END, 20, 21, 22],
        prompt_len=1,
    )
    state = ThinkingBudgetState(req_states, MockDistinctEndReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = _apply(state, logits, input_ids=[22], local_pos=[0])

    assert torch.all(out == 0)


def test_v2_thinking_budget_ignores_plain_request():
    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=1)
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams())
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = _apply(state, logits, input_ids=[12], local_pos=[0])

    assert torch.all(out == 0)


def test_v2_greedy_sampling_applies_thinking_budget():
    """Greedy-only requests must not bypass thinking-budget processing."""
    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=1)
    sampler = Sampler(
        vllm_config=SimpleNamespace(reasoning_config=MockReasoningConfig()),
        max_num_reqs=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
        req_states=req_states,
    )
    sampler.add_request(
        req_idx=3,
        sampling_params=SamplingParams(
            temperature=0.0,
            thinking_token_budget=3,
        ),
    )
    sampler.apply_staged_writes()

    idx_mapping = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    idx_mapping_np = idx_mapping.cpu().numpy()
    expanded_idx_mapping = idx_mapping.clone()
    input_ids = torch.tensor([12], dtype=torch.int32, device=DEVICE)
    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = sampler.apply_sampling_params(
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        torch.tensor([4], dtype=torch.int32, device=DEVICE),
        input_ids,
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
        np.full(1, 4, dtype=np.int64),
    )

    assert out[0, END].item() == pytest.approx(1.0e9)


def test_v2_thinking_budget_latest_prefill_end_disables_forcing():
    req_states = _make_req_states(
        [1, START, 10, 11, 12, END, 13],
        prompt_len=1,
    )
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = _apply(state, logits, input_ids=[13], local_pos=[0])

    assert torch.all(out == 0)


def test_v2_thinking_budget_uses_latest_prefill_start_boundary():
    req_states = _make_req_states(
        [1, START, 10, 11, 12, END, 13, START, 14, 15, 16],
        prompt_len=1,
    )
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = _apply(state, logits, input_ids=[16], local_pos=[0])

    assert out[0, END] == pytest.approx(1.0e9)


def test_v2_thinking_budget_incrementally_scans_long_generation():
    """Guard against rescanning the full token history on every decode step."""
    tokens = [1, START, *([10] * 16382)]
    req_states = _make_req_states(tokens)
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=32768))
    state.apply_staged_writes()

    _apply(state, torch.zeros((1, VOCAB_SIZE), device=DEVICE), [10], [0])
    assert state.cached_scan_pos[3].item() == len(tokens)

    req_states.all_token_ids.stage_write(3, len(tokens), [10])
    req_states.total_len.stage_write_elem(3, len(tokens) + 1)
    req_states.apply_staged_writes()
    _apply(state, torch.zeros((1, VOCAB_SIZE), device=DEVICE), [10], [0])

    assert state.cached_scan_pos[3].item() == len(tokens) + 1


def test_v2_thinking_budget_clamps_oversized_budget():
    """Budgets beyond int32 must not crash and behave as unlimited."""
    req_states = _make_req_states([1, START, 10, 11, 12], prompt_len=1)
    state = ThinkingBudgetState(req_states, MockReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=2**40))
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = _apply(state, logits, input_ids=[12], local_pos=[0])

    assert torch.all(out == 0)


def test_v2_thinking_budget_continues_end_prefix_from_prompt():
    """A resumed prompt ending with a partial forced-end marker must not
    restart the marker sequence and duplicate its first token."""
    req_states = _make_req_states([1, START, 10, 11, END_A], prompt_len=5)
    state = ThinkingBudgetState(req_states, MockMultiTokenEndReasoningConfig())
    state.add_request(3, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    out = _apply(state, logits, input_ids=[END_A], local_pos=[0])

    assert out[0, END_B] == pytest.approx(1.0e9)
    assert out[0, END_A] == 0


@pytest.fixture(scope="module")
def inkling_budget_model(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("inkling-budget")
    markers = {
        CONTENT_THINKING: START,
        END_MESSAGE: END,
        CONTENT_MODEL_END_SAMPLING: END_SAMPLING,
        CONTENT_INVOKE_TOOL_JSON: TOOL_START,
    }
    marker_ids = set(markers.values())
    vocab = {f"t{i}": i for i in range(VOCAB_SIZE) if i not in marker_ids}
    tokenizer = Tokenizer(WordLevel(vocab | markers, unk_token="t0"))
    tokenizer.add_special_tokens(list(markers))
    TokenizersBackend(tokenizer_object=tokenizer).save_pretrained(tmp_path)
    hf_config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        architectures=["LlamaForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    hf_config.save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def inkling_reasoning_config(inkling_budget_model):
    config = ReasoningConfig(reasoning_parser="inkling")
    config.initialize_token_ids(ModelConfig(model=str(inkling_budget_model)))
    return config


@pytest.mark.parametrize("mode", ["per_block", "total"])
def test_v2_thinking_budget_after_natural_close(inkling_reasoning_config, mode):
    prompt = [START, *([10] * 20), END]
    generated = [START, *([10] * 10), END, TOOL_START, START, *([12] * 10), END, START]
    tokens = prompt + generated + [11] * 5
    req_states = _make_req_states(tokens, prompt_len=len(prompt))
    state = ThinkingBudgetState(req_states, inkling_reasoning_config)
    state.add_request(
        3, SamplingParams(thinking_token_budget=16, thinking_budget_mode=mode)
    )
    state.apply_staged_writes()

    logits = torch.zeros((1, VOCAB_SIZE), device=DEVICE)
    assert torch.all(_apply(state, logits, [11], [0]) == 0)

    req_states.all_token_ids.stage_write(3, len(tokens), [11])
    req_states.total_len.stage_write_elem(3, len(tokens) + 1)
    req_states.apply_staged_writes()

    out = _apply(state, logits, [11], [0])
    if mode == "total":
        assert out[0, END] == 0
        assert torch.isneginf(out[0]).sum().item() == VOCAB_SIZE - 1
    else:
        assert torch.all(out == 0)


def test_v2_total_thinking_budget_does_not_charge_drafts(inkling_reasoning_config):
    tokens = [1, START, *([10] * 10), END, START]
    req_states = _make_req_states(tokens)
    state = ThinkingBudgetState(req_states, inkling_reasoning_config)
    state.add_request(
        3, SamplingParams(thinking_token_budget=16, thinking_budget_mode="total")
    )
    state.apply_staged_writes()

    draft = [START, *([11] * 6)]
    positions = list(range(7))
    logits = torch.zeros((7, VOCAB_SIZE), device=DEVICE)
    logits[:, 11] = 1
    logits[0, 12] = 2
    out = _apply(state, logits, draft, positions)
    assert out[6, END] == 0
    assert torch.isneginf(out[6]).sum().item() == VOCAB_SIZE - 1

    sampled, num_sampled = rejection_sample(
        target_logits=logits,
        draft_logits_cache=None,
        draft_sampled=torch.tensor(draft, device=DEVICE),
        cu_num_logits=torch.tensor([0, 7], dtype=torch.int32, device=DEVICE),
        pos=torch.arange(len(tokens) - 1, len(tokens) + 6, device=DEVICE),
        idx_mapping=torch.tensor([3], dtype=torch.int32, device=DEVICE),
        expanded_idx_mapping=torch.full((7,), 3, dtype=torch.int32, device=DEVICE),
        expanded_local_pos=torch.arange(7, dtype=torch.int32, device=DEVICE),
        temperature=torch.zeros(4, device=DEVICE),
        seed=torch.zeros(4, dtype=torch.int64, device=DEVICE),
        num_speculative_steps=6,
    )
    assert num_sampled.item() == 1
    assert sampled[0, 0].item() == 12
    req_states.all_token_ids.stage_write(3, len(tokens), [12])
    req_states.total_len.stage_write_elem(3, len(tokens) + 1)
    req_states.apply_staged_writes()

    # Only the sampled replacement spent budget. Five draft tokens still fit.
    out = _apply(state, torch.zeros_like(logits), [12, *([11] * 6)], positions)
    assert torch.all(out[:5] == 0)
    assert out[5, END] == 0
    assert torch.isneginf(out[5]).sum().item() == VOCAB_SIZE - 1


@pytest.mark.parametrize("in_reasoning", [False, True])
def test_v2_total_thinking_budget_preserves_masks(
    inkling_reasoning_config, in_reasoning
):
    latest = START if in_reasoning else END
    state = ThinkingBudgetState(_make_req_states([1, latest]), inkling_reasoning_config)
    state.add_request(
        3, SamplingParams(thinking_token_budget=0, thinking_budget_mode="total")
    )
    state.apply_staged_writes()

    logits = torch.full((1, VOCAB_SIZE), -float("inf"), device=DEVICE)
    logits[0, START] = 0
    expected = logits.cpu()
    torch.testing.assert_close(_apply(state, logits, [latest], [0]), expected)

    if not in_reasoning:
        logits[0, 12] = 0
        expected[0, START] = -float("inf")
        expected[0, 12] = 0
        torch.testing.assert_close(_apply(state, logits, [latest], [0]), expected)


class TwoThinkingBlocks(LogitsProcessor):
    tokens = [START, *([10] * 10), END, START, *([11] * 7)]

    def __init__(self, vllm_config, req_states):
        self.preferred = torch.tensor(self.tokens, device=req_states.device)

    def apply(self, logits, ctx):
        token = self.preferred[ctx.pos.clamp(max=len(self.tokens) - 1)]
        logits.zero_()
        logits.scatter_(1, token[:, None], 1.0)
        return logits


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Total mode requires CUDA")
def test_llm_total_thinking_budget_closes_second_block(
    vllm_runner, inkling_budget_model
):
    """Greedy generation spends only the remaining budget after a natural close."""
    config = LlamaConfig.from_pretrained(inkling_budget_model)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        LlamaForCausalLM(config).save_pretrained(inkling_budget_model)
    with vllm_runner(
        str(inkling_budget_model),
        dtype="float16",
        max_model_len=64,
        max_num_seqs=2,
        gpu_memory_utilization=0.35,
        enforce_eager=True,
        reasoning_parser="inkling",
        logits_processors=[TwoThinkingBlocks],
    ) as model:
        outputs = model.llm.generate(
            [{"prompt_token_ids": [1]}, {"prompt_token_ids": [1]}],
            [
                SamplingParams(
                    temperature=0,
                    max_tokens=len(TwoThinkingBlocks.tokens),
                    thinking_token_budget=16,
                    thinking_budget_mode=mode,
                )
                for mode in ("per_block", "total")
            ],
            use_tqdm=False,
        )
    per_block, total = [output.outputs[0].token_ids for output in outputs]
    assert list(per_block) == TwoThinkingBlocks.tokens
    assert list(total) == [*TwoThinkingBlocks.tokens[:-1], END]
