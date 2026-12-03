# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext
from vllm.v1.worker.gpu.states import RequestState

if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig

_INT32_MAX = np.iinfo(np.int32).max
_COLD_SCAN_BLOCK = 1024
_VOCAB_BLOCK = 1024
_OUTSIDE: tl.constexpr = tl.constexpr(0)
_REASONING: tl.constexpr = tl.constexpr(1)
_TOOL_ARGS: tl.constexpr = tl.constexpr(2)


class ThinkingBudgetState:
    """Model Runner V2 state for per-request thinking token budgets."""

    def __init__(
        self,
        req_states: RequestState,
        reasoning_config: "ReasoningConfig | None",
    ):
        self.req_states = req_states
        self.max_num_reqs = req_states.max_num_reqs
        self.device = req_states.device

        start_ids = (
            []
            if reasoning_config is None
            else reasoning_config.reasoning_start_token_ids or []
        )
        end_ids = (
            []
            if reasoning_config is None
            else reasoning_config.reasoning_end_token_ids or []
        )
        natural_end_ids = (
            []
            if reasoning_config is None
            else reasoning_config.natural_reasoning_end_token_ids or []
        )
        self.enabled = bool(start_ids and end_ids and natural_end_ids)
        if not self.enabled:
            return

        assert reasoning_config is not None
        self.thinking_token_budget = UvaBackedTensor(
            self.max_num_reqs, dtype=torch.int32
        )
        self.thinking_token_budget.np.fill(-1)
        self.thinking_token_budget.copy_to_uva()
        self.inkling_tokens = reasoning_config.inkling_thinking_budget_tokens
        self.total_thinking_token_budget: UvaBackedTensor | None = None
        if self.inkling_tokens is not None:
            self.total_thinking_token_budget = UvaBackedTensor(
                self.max_num_reqs, dtype=torch.int32
            )
            self.total_thinking_token_budget.np.fill(-1)
            self.total_thinking_token_budget.copy_to_uva()
            self.total_scan_pos = torch.full(
                (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
            )
            self.total_count = torch.empty_like(self.total_scan_pos)
            self.total_block_state = torch.empty_like(self.total_scan_pos)

        self.cached_last_start = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
        )
        self.cached_last_end = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
        )
        self.cached_scan_pos = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._reset_reqs: list[int] = []
        self._budget_dirty = False

        self.reasoning_start_token_ids = torch.tensor(
            start_ids, dtype=torch.int32, device=self.device
        )
        self.natural_reasoning_end_token_ids = torch.tensor(
            natural_end_ids, dtype=torch.int32, device=self.device
        )
        self.reasoning_end_token_ids = torch.tensor(
            end_ids, dtype=torch.int32, device=self.device
        )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        if not self.enabled:
            return False
        budget = sampling_params.thinking_token_budget
        use_thinking_budget = budget is not None
        if budget is None:
            budget = -1
        else:
            budget = min(budget, _INT32_MAX)
            self._reset_reqs.append(req_idx)
        if self.total_thinking_token_budget is not None:
            total_budget = -1
            if sampling_params.thinking_budget_mode == "total":
                total_budget = budget
                budget = -1
            if self.total_thinking_token_budget.np[req_idx] != total_budget:
                self.total_thinking_token_budget.np[req_idx] = total_budget
                self._budget_dirty = True
        if self.thinking_token_budget.np[req_idx] != budget:
            self.thinking_token_budget.np[req_idx] = budget
            self._budget_dirty = True
        return use_thinking_budget

    def apply_staged_writes(self) -> None:
        if not self.enabled:
            return
        if self._reset_reqs:
            idx = async_tensor_h2d(
                self._reset_reqs, dtype=torch.int64, device=self.device
            )
            self.cached_last_start.index_fill_(0, idx, -1)
            self.cached_last_end.index_fill_(0, idx, -1)
            self.cached_scan_pos.index_fill_(0, idx, 0)
            if self.total_thinking_token_budget is not None:
                self.total_scan_pos.index_fill_(0, idx, -1)
            self._reset_reqs.clear()
        if self._budget_dirty:
            self.thinking_token_budget.copy_to_uva()
            if self.total_thinking_token_budget is not None:
                self.total_thinking_token_budget.copy_to_uva()
            self._budget_dirty = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> None:
        if not self.enabled:
            return
        idx_mapping_np = ctx.idx_mapping_np
        if np.any(self.thinking_token_budget.np[idx_mapping_np] >= 0):
            self._apply_per_block_budget(logits, ctx)

        if self.total_thinking_token_budget is not None and np.any(
            self.total_thinking_token_budget.np[idx_mapping_np] >= 0
        ):
            self._apply_total_budget(logits, ctx)

    def _apply_per_block_budget(self, logits: torch.Tensor, ctx: LogitsContext) -> None:
        apply_thinking_budget(
            logits,
            ctx.idx_mapping,
            ctx.expanded_idx_mapping,
            self.thinking_token_budget.gpu,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            ctx.input_ids,
            ctx.expanded_local_pos,
            self.cached_last_start,
            self.cached_last_end,
            self.cached_scan_pos,
            self.reasoning_start_token_ids,
            self.natural_reasoning_end_token_ids,
            self.reasoning_end_token_ids,
        )

    def _apply_total_budget(self, logits: torch.Tensor, ctx: LogitsContext) -> None:
        tokens = self.inkling_tokens
        budgets = self.total_thinking_token_budget
        assert tokens is not None and budgets is not None
        all_token_ids = self.req_states.all_token_ids.gpu
        _update_total_budget_kernel[(ctx.idx_mapping.shape[0],)](
            ctx.idx_mapping,
            budgets.gpu,
            all_token_ids,
            all_token_ids.stride(0),
            self.req_states.prompt_len.gpu,
            self.req_states.total_len.gpu,
            self.total_scan_pos,
            self.total_count,
            self.total_block_state,
            *tokens,
            _COLD_SCAN_BLOCK,
        )
        _apply_total_budget_kernel[(logits.shape[0],)](
            logits,
            logits.stride(0),
            ctx.expanded_idx_mapping,
            ctx.input_ids,
            ctx.expanded_local_pos,
            budgets.gpu,
            all_token_ids,
            all_token_ids.stride(0),
            self.req_states.total_len.gpu,
            self.total_count,
            self.total_block_state,
            *tokens,
            logits.shape[1],
            _VOCAB_BLOCK,
        )


@triton.jit
def _load_effective_token(
    all_token_ids_ptr,
    all_token_ids_stride,
    input_ids_ptr,
    cur_req_first_pos,
    req_state_idx,
    total_len,
    pos,
):
    if pos < total_len:
        return tl.load(all_token_ids_ptr + req_state_idx * all_token_ids_stride + pos)
    # In decode/spec-decode, input_ids at local position 0 is the already
    # committed last sampled token. Effective draft-prefix positions start at
    # local position 1.
    input_pos = cur_req_first_pos + pos - total_len + 1
    return tl.load(input_ids_ptr + input_pos)


@triton.jit
def _inkling_closes_block(token, END: tl.constexpr, END_SAMPLING: tl.constexpr):
    return (token == END) | (token == END_SAMPLING)


@triton.jit
def _advance_total_budget(
    token,
    state,
    START: tl.constexpr,
    END: tl.constexpr,
    END_SAMPLING: tl.constexpr,
    TOOL_START: tl.constexpr,
):
    opens = (token == START) & (state != _TOOL_ARGS)
    opens_tool = token == TOOL_START
    closes = _inkling_closes_block(token, END, END_SAMPLING)
    reasoning_token = (state == _REASONING) & ~opens & ~opens_tool & ~closes
    state = tl.where(opens, _REASONING, state)
    state = tl.where(opens_tool, _TOOL_ARGS, state)
    return tl.where(closes, _OUTSIDE, state), reasoning_token


@triton.jit
def _update_total_budget_kernel(
    req_ids_ptr,
    budgets_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    total_len_ptr,
    scan_pos_ptr,
    count_ptr,
    block_state_ptr,
    START: tl.constexpr,
    END: tl.constexpr,
    END_SAMPLING: tl.constexpr,
    TOOL_START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req_idx = tl.load(req_ids_ptr + tl.program_id(0)).to(tl.int64)
    if tl.load(budgets_ptr + req_idx) < 0:
        return

    row_ptr = all_token_ids_ptr + req_idx * all_token_ids_stride
    total_len = tl.load(total_len_ptr + req_idx)
    scan_pos = tl.load(scan_pos_ptr + req_idx)
    prompt_len = tl.load(prompt_len_ptr + req_idx)
    if scan_pos < 0 or scan_pos > total_len:
        count = 0
        state = _OUTSIDE
        # Seed the block state from the prompt's unfinished suffix.
        hi = prompt_len
        marker_pos = -1
        while hi > 0 and marker_pos < 0:
            lo = tl.maximum(hi - BLOCK, 0)
            pos = lo + tl.arange(0, BLOCK)
            tokens = tl.load(row_ptr + pos, pos < hi, other=-1)
            boundary = _inkling_closes_block(tokens, END, END_SAMPLING)
            marker_pos = tl.max(tl.where(boundary, pos, -1), axis=0)
            hi = lo
        scan_pos = marker_pos + 1
    else:
        count = tl.load(count_ptr + req_idx)
        state = tl.load(block_state_ptr + req_idx)

    for pos in tl.range(scan_pos, total_len):
        token = tl.load(row_ptr + pos)
        state, reasoning_token = _advance_total_budget(
            token, state, START, END, END_SAMPLING, TOOL_START
        )
        count += (reasoning_token & (pos >= prompt_len)).to(tl.int32)

    tl.store(scan_pos_ptr + req_idx, total_len)
    tl.store(count_ptr + req_idx, count)
    tl.store(block_state_ptr + req_idx, state)


@triton.jit
def _apply_total_budget_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    input_ids_ptr,
    expanded_local_pos_ptr,
    budgets_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    count_ptr,
    block_state_ptr,
    START: tl.constexpr,
    END: tl.constexpr,
    END_SAMPLING: tl.constexpr,
    TOOL_START: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    budget = tl.load(budgets_ptr + req_idx)
    if budget < 0:
        return

    local_pos = tl.load(expanded_local_pos_ptr + row)
    total_len = tl.load(total_len_ptr + req_idx)
    count = tl.load(count_ptr + req_idx)
    state = tl.load(block_state_ptr + req_idx)
    # Verification rows share committed state and replay only their own prefix.
    for offset in tl.range(local_pos):
        token = _load_effective_token(
            all_token_ids_ptr,
            all_token_ids_stride,
            input_ids_ptr,
            row - local_pos,
            req_idx,
            total_len,
            total_len + offset,
        )
        state, reasoning_token = _advance_total_budget(
            token, state, START, END, END_SAMPLING, TOOL_START
        )
        count += reasoning_token.to(tl.int32)
    if count < budget:
        return

    row_ptr = logits_ptr + row * logits_stride
    offsets = tl.arange(0, BLOCK)
    if state == _REASONING:
        if tl.load(row_ptr + END) > -float("inf"):
            for block in tl.range(tl.cdiv(VOCAB_SIZE, BLOCK)):
                ids = block * BLOCK + offsets
                tl.store(
                    row_ptr + ids, -float("inf"), (ids < VOCAB_SIZE) & (ids != END)
                )
    elif state == _OUTSIDE and tl.load(row_ptr + START) > -float("inf"):
        block = 0
        has_alternative = False
        while block * BLOCK < VOCAB_SIZE and not has_alternative:
            ids = block * BLOCK + offsets
            scores = tl.load(
                row_ptr + ids, (ids < VOCAB_SIZE) & (ids != START), other=-float("inf")
            )
            has_alternative = tl.max(scores, axis=0) > -float("inf")
            block += 1
        if has_alternative:
            tl.store(row_ptr + START, -float("inf"))


@triton.jit
def _update_committed_marker_cache_kernel(
    req_ids_ptr,
    thinking_token_budget_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    cached_last_start_ptr,
    cached_last_end_ptr,
    cached_scan_pos_ptr,
    reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    MAX_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req_state_idx = tl.load(req_ids_ptr + tl.program_id(0))
    budget = tl.load(thinking_token_budget_ptr + req_state_idx)
    if budget < 0:
        return

    total_len = tl.load(total_len_ptr + req_state_idx)
    scan_pos = tl.load(cached_scan_pos_ptr + req_state_idx)
    last_start = tl.load(cached_last_start_ptr + req_state_idx)
    last_end = tl.load(cached_last_end_ptr + req_state_idx)

    if scan_pos > total_len:
        scan_pos = 0
        last_start = -1
        last_end = -1

    if scan_pos == 0 and last_start < 0 and last_end < 0:
        # Cold scan: walk backward in vectorized blocks, stopping at the first
        # block with a marker; only the relative order of the two positions
        # found matters below.
        block_hi = total_len
        while block_hi > 0 and last_start < 0 and last_end < 0:
            block_lo = block_hi - BLOCK
            if block_lo < 0:
                block_lo = 0
            offs = block_lo + tl.arange(0, BLOCK)

            start_match = (offs < block_hi) & (offs + START_LEN <= total_len)
            for j in tl.static_range(0, START_LEN):
                expected = tl.load(reasoning_start_token_ids_ptr + j)
                actual = tl.load(
                    all_token_ids_ptr + req_state_idx * all_token_ids_stride + offs + j,
                    mask=offs + j < total_len,
                    other=-1,
                )
                start_match = start_match & (actual == expected)

            end_match = (offs < block_hi) & (offs + NATURAL_END_LEN <= total_len)
            for j in tl.static_range(0, NATURAL_END_LEN):
                expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                actual = tl.load(
                    all_token_ids_ptr + req_state_idx * all_token_ids_stride + offs + j,
                    mask=offs + j < total_len,
                    other=-1,
                )
                end_match = end_match & (actual == expected)

            last_start = tl.max(tl.where(start_match, offs, -1), axis=0)
            last_end = tl.max(tl.where(end_match, offs, -1), axis=0)
            block_hi = block_lo
    else:
        for i in tl.range(scan_pos, total_len):
            if i + START_LEN <= total_len:
                start_match = True
                for j in tl.static_range(0, START_LEN):
                    expected = tl.load(reasoning_start_token_ids_ptr + j)
                    actual = tl.load(
                        all_token_ids_ptr + req_state_idx * all_token_ids_stride + i + j
                    )
                    start_match = start_match & (actual == expected)
                if start_match:
                    last_start = i

            if i + NATURAL_END_LEN <= total_len:
                end_match = True
                for j in tl.static_range(0, NATURAL_END_LEN):
                    expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                    actual = tl.load(
                        all_token_ids_ptr + req_state_idx * all_token_ids_stride + i + j
                    )
                    end_match = end_match & (actual == expected)
                if end_match:
                    last_end = i

    tl.store(cached_last_start_ptr + req_state_idx, last_start)
    tl.store(cached_last_end_ptr + req_state_idx, last_end)
    new_scan_pos = total_len - (MAX_LEN - 1)
    if new_scan_pos < 0:
        new_scan_pos = 0
    tl.store(cached_scan_pos_ptr + req_state_idx, new_scan_pos)


@triton.jit
def _thinking_budget_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    thinking_token_budget_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    input_ids_ptr,
    expanded_local_pos_ptr,
    cached_last_start_ptr,
    cached_last_end_ptr,
    reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr,
    reasoning_end_token_ids_ptr,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    END_LEN: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    budget = tl.load(thinking_token_budget_ptr + req_state_idx)
    if budget < 0:
        return

    local_pos = tl.load(expanded_local_pos_ptr + token_idx)
    cur_req_first_pos = token_idx - local_pos
    total_len = tl.load(total_len_ptr + req_state_idx)
    effective_len = total_len + local_pos

    last_start = tl.load(cached_last_start_ptr + req_state_idx)
    last_end = tl.load(cached_last_end_ptr + req_state_idx)

    start_lo = total_len - START_LEN + 1
    if start_lo < 0:
        start_lo = 0
    for i in tl.range(start_lo, effective_len - START_LEN + 1):
        start_match = True
        for j in tl.static_range(0, START_LEN):
            expected = tl.load(reasoning_start_token_ids_ptr + j)
            actual = _load_effective_token(
                all_token_ids_ptr,
                all_token_ids_stride,
                input_ids_ptr,
                cur_req_first_pos,
                req_state_idx,
                total_len,
                i + j,
            )
            start_match = start_match & (actual == expected)
        if start_match:
            last_start = i

    end_lo = total_len - NATURAL_END_LEN + 1
    if end_lo < 0:
        end_lo = 0
    for i in tl.range(end_lo, effective_len - NATURAL_END_LEN + 1):
        end_match = True
        for j in tl.static_range(0, NATURAL_END_LEN):
            expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
            actual = _load_effective_token(
                all_token_ids_ptr,
                all_token_ids_stride,
                input_ids_ptr,
                cur_req_first_pos,
                req_state_idx,
                total_len,
                i + j,
            )
            end_match = end_match & (actual == expected)
        if end_match:
            last_end = i

    if last_start < 0 or last_start <= last_end:
        return

    reasoning_start = last_start + START_LEN
    # If the request resumes from a prompt that already contains generated
    # reasoning content, count it against the remaining budget.
    num_reasoning_tokens = effective_len - reasoning_start
    if num_reasoning_tokens < budget:
        return

    # If the tail already ends with a prefix of the forced end sequence
    # (even from a resumed prompt), continue from the next marker token.
    end_prefix_len = 0
    max_prefix_len = END_LEN - 1
    if effective_len < max_prefix_len:
        max_prefix_len = effective_len

    for prefix_len in tl.static_range(1, END_LEN):
        if prefix_len <= max_prefix_len:
            prefix_match = True
            suffix_start = effective_len - prefix_len
            for j in tl.static_range(0, END_LEN):
                if j < prefix_len:
                    expected = tl.load(reasoning_end_token_ids_ptr + j)
                    actual = _load_effective_token(
                        all_token_ids_ptr,
                        all_token_ids_stride,
                        input_ids_ptr,
                        cur_req_first_pos,
                        req_state_idx,
                        total_len,
                        suffix_start + j,
                    )
                    prefix_match = prefix_match & (actual == expected)
            if prefix_match:
                end_prefix_len = prefix_len

    force_token_id = tl.load(reasoning_end_token_ids_ptr + end_prefix_len)
    tl.store(logits_ptr + token_idx * logits_stride + force_token_id, 1.0e9)


def apply_thinking_budget(
    logits: torch.Tensor,
    req_ids: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    thinking_token_budget: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    cached_last_start: torch.Tensor,
    cached_last_end: torch.Tensor,
    cached_scan_pos: torch.Tensor,
    reasoning_start_token_ids: torch.Tensor,
    natural_reasoning_end_token_ids: torch.Tensor,
    reasoning_end_token_ids: torch.Tensor,
) -> None:
    num_tokens = logits.shape[0]
    start_len = reasoning_start_token_ids.shape[0]
    natural_end_len = natural_reasoning_end_token_ids.shape[0]
    end_len = reasoning_end_token_ids.shape[0]

    _update_committed_marker_cache_kernel[(req_ids.shape[0],)](
        req_ids,
        thinking_token_budget,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        cached_last_start,
        cached_last_end,
        cached_scan_pos,
        reasoning_start_token_ids,
        natural_reasoning_end_token_ids,
        START_LEN=start_len,
        NATURAL_END_LEN=natural_end_len,
        MAX_LEN=max(start_len, natural_end_len),
        BLOCK=_COLD_SCAN_BLOCK,
    )

    _thinking_budget_kernel[(num_tokens,)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        thinking_token_budget,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        input_ids,
        expanded_local_pos,
        cached_last_start,
        cached_last_end,
        reasoning_start_token_ids,
        natural_reasoning_end_token_ids,
        reasoning_end_token_ids,
        START_LEN=start_len,
        NATURAL_END_LEN=natural_end_len,
        END_LEN=end_len,
    )
