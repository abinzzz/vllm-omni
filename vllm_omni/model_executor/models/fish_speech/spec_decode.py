# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""INT8 draft and BF16 verification of whole Fish Speech S2 Pro frames on MRv2.

A decode step holds two rows per request. Row 0 is the input single-step decoding would run. An INT8 copy of the
Slow AR and Fast AR drafts the frame that follows it, and that frame is row 1. The BF16 model runs both rows and
samples each with the noise of its own frame, so a draft only decides whether row 1 is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm import envs
from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from vllm_omni.model_executor.models.qwen3_tts.int8_drafter import Qwen3TTSInt8Drafter
from vllm_omni.worker.omni_sampler import OmniSampler, OmniSamplingOutput, first_logit_batch
from vllm_omni.worker.warmup import is_warmup_request

from .fish_speech_slow_ar import FishSpeechSlowARForConditionalGeneration
from .fused_fast_ar import Int8FastAR

if TYPE_CHECKING:
    from vllm_omni.worker.model_states.mtp_model_state import MTPState
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState


@dataclass
class DraftBatch:
    """The drafted rows of one step. Tensors are indexed by position in ``req_ids``."""

    req_ids: list[str]
    slots: list[int]
    rows_np: np.ndarray
    rows: torch.Tensor
    starts: torch.Tensor  # flat index of row 0, row 1 follows it
    usable: torch.Tensor
    tokens: torch.Tensor
    codes: torch.Tensor
    uniforms: torch.Tensor  # [2 * B, ...], the drafted frame of every request, then the frame after it
    offsets: list[int]  # generator offset after the drafted frame


@dataclass
class VerifiedFrames:
    batch: DraftBatch
    accepted: torch.Tensor
    codes: torch.Tensor
    valid: torch.Tensor
    embeds: torch.Tensor


def select_rows(input_batch: InputBatch, rows_np: np.ndarray, rows: torch.Tensor, tokens: torch.Tensor) -> InputBatch:
    """View of ``input_batch`` with one logit per request of ``rows``, read at the flat token index ``tokens``."""
    count = len(rows_np)
    slots = input_batch.idx_mapping[rows]
    return replace(
        input_batch,
        req_ids=[input_batch.req_ids[row] for row in rows_np],
        num_reqs=count,
        num_reqs_after_padding=count,
        idx_mapping=slots,
        idx_mapping_np=input_batch.idx_mapping_np[rows_np],
        expanded_idx_mapping=slots,
        expanded_local_pos=torch.zeros_like(input_batch.expanded_local_pos[:count]),
        logits_indices=tokens,
        cu_num_logits=torch.arange(count + 1, dtype=input_batch.cu_num_logits.dtype, device=tokens.device),
        cu_num_logits_np=np.arange(count + 1, dtype=input_batch.cu_num_logits_np.dtype),
        seq_lens=input_batch.seq_lens[rows],
        is_prefilling_np=np.zeros(count, dtype=bool),
        num_scheduled_tokens=np.ones(count, dtype=np.int32),
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
    )


class FishSpeechSampler(OmniSampler):
    """The stock sampler, with verification on steps that carry drafts."""

    speculator: FishSpeechSpeculator

    def sample_step(self, hidden_states, input_batch, req_states, grammar_output, standard_sample):
        if input_batch.num_draft_tokens == 0:
            return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        return self.speculator.verify(hidden_states, input_batch, req_states)


class FishSpeechSpeculator(BaseSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        parallel = vllm_config.parallel_config
        backend = vllm_config.attention_config.backend
        capability = current_platform.get_device_capability(device.index)
        if (
            not current_platform.is_cuda()
            or capability is None
            or capability.major < 8
            or backend is None
            or backend.name != "FLASH_ATTN"
            or vllm_config.model_config.dtype != torch.bfloat16
            or vllm_config.model_config.quantization is not None
            or not envs.VLLM_BATCH_INVARIANT
            or parallel.tensor_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or vllm_config.cache_config.enable_prefix_caching
            or not vllm_config.scheduler_config.async_scheduling
        ):
            raise ValueError(
                "Fish Speech INT8 drafting requires BF16 weights, FlashAttention on CUDA SM80+, async scheduling, "
                "VLLM_BATCH_INVARIANT=1, a single device, and disabled prefix caching"
            )
        if vllm_config.num_speculative_tokens != 1:
            raise ValueError("Fish Speech INT8 drafting requires num_speculative_tokens=1")
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.pending: dict[str, torch.Tensor] = {}
        self.batch: DraftBatch | None = None
        self.verified: VerifiedFrames | None = None

    def bind_model_state(self, state: OmniModelState) -> None:
        model = state.model
        if not isinstance(model, FishSpeechSlowARForConditionalGeneration):
            raise ValueError("fish_speech_int8 requires the Fish Speech S2 Pro Slow AR")
        if model.fast_ar._fused is None:
            raise ValueError("fish_speech_int8 requires fish_speech_fused_fast_ar: true")
        self.state = state
        self.model = model
        self.sampler = model.frame_sampler
        self.sampler.speculator = self
        self.drafter = Qwen3TTSInt8Drafter(model, self.vllm_config)
        self.fast_ar = model.fast_ar._fused
        self.draft_fast_ar = Int8FastAR(self.fast_ar)
        sampling = {"temperature": 0.8, "top_k": 30, "top_p": 0.9}
        self.sampling = sampling | {k: v for k, v in model.mtp_sampling_params.items() if k in sampling}
        state.audio_speculator = self

    def bind_kv_cache(self, config: Any, tables: Any) -> None:
        if len(config.kv_cache_groups) != 1 or tables.cp_size != 1:
            raise ValueError("Fish Speech INT8 drafting requires one unsharded KV cache group")
        self.drafter.block_tables = tables
        self.drafter.layer_names = list(config.kv_cache_groups[0].layer_names)
        self.drafter.graphs.clear()

    def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
        pass

    def capture(self) -> None:
        pass

    def propose(self, *args: Any, dummy_run: bool = False, **kwargs: Any) -> torch.Tensor | None:
        if dummy_run:
            return None
        raise RuntimeError("Fish Speech frames are drafted during model input preparation")

    def release_request(self, req_id: str) -> None:
        self.pending.pop(req_id, None)

    def _find_generator(self, req_id: str, slot: int) -> torch.Generator | None:
        """The request's Fast AR generator, or None if single-step decoding must handle the request."""
        params = self.state.intermediate_buffer.buffers[slot].get("sampling_params")
        if (
            params is None
            or params.logprobs is not None
            or params.repetition_penalty != 1.0
            or params.presence_penalty != 0.0
            or params.frequency_penalty != 0.0
        ):
            return None
        return self.state._mtp_state._get_mtp_generator(req_id, params, self.state.device)

    def _embed_frames(self, tokens: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        return self.model.embed_frame(tokens, self.model.embed_input_ids(tokens), codes)

    def _predict_codes(
        self, fast_ar: Any, hidden: torch.Tensor, tokens: torch.Tensor, uniforms: torch.Tensor
    ) -> torch.Tensor:
        semantic = (tokens - self.model._semantic_begin_id).clamp(0, self.model._codebook_size - 1)
        return fast_ar.run(hidden, semantic, uniforms=uniforms, **self.sampling)

    def prepare_inputs(
        self,
        state: OmniModelState,
        input_batch: InputBatch,
        input_ids: torch.Tensor,
        embeds: torch.Tensor,
        req_states: Any,
        mtp_batch_descriptor_dispatcher: Any = None,
    ) -> set[int]:
        """Write both input rows of each drafting request and return the batch rows handled."""
        self.batch = None
        mtp = state._mtp_state
        picked = []
        for row in np.flatnonzero(input_batch.num_draft_tokens_per_req[: input_batch.num_reqs] == 1):
            req_id, slot = input_batch.req_ids[row], int(input_batch.idx_mapping_np[row])
            anchor = self.pending.pop(req_id, None)
            if anchor is not None and mtp.ready.get(slot) == req_id:
                picked.append((row, req_id, slot, anchor, mtp._mtp_generators[req_id]))
        if not picked:
            return set()
        rows_list, req_ids, slots, anchors, generators = map(list, zip(*picked))
        rows_np = np.asarray(rows_list)
        rows, starts, slot_rows = async_tensor_h2d(
            np.stack((rows_np, input_batch.query_start_loc_np[rows_np], slots)), dtype=torch.long, device=embeds.device
        )
        feedback = mtp.embeds[slot_rows].to(embeds.dtype)
        embeds[starts] = feedback
        positions = input_batch.positions[starts]
        context = self.max_model_len
        if len(rows_np) == 1:
            length = int(input_batch.num_computed_tokens_np[rows_np[0]]) + 2
            context = next(size for size in (128, 256, 512, 1024, context) if size >= length)
        # The target forward overwrites the KV this pass writes for row 0.
        hidden, logits = self.drafter.forward(rows, starts, positions, feedback, context)
        logits = logits.masked_fill(~self.model._semantic_allowed_mask, float("-inf"))
        tokens = self.sampler.base_sampler(logits, select_rows(input_batch, rows_np, rows, starts)).sampled_token_ids[:, 0]

        drafted = self.fast_ar.draw_uniforms(generators)
        offsets = [generator.get_offset() for generator in generators]
        uniforms = torch.cat((drafted, self.fast_ar.draw_uniforms(generators)))
        codes = self._predict_codes(self.draft_fast_ar, hidden, tokens, drafted)
        embeds[starts + 1] = self._embed_frames(tokens, codes).to(embeds.dtype)
        input_ids[starts + 1] = tokens.to(input_ids.dtype)
        usable = positions == torch.stack(anchors)
        self.batch = DraftBatch(req_ids, slots, rows_np, rows, starts, usable, tokens, codes, uniforms, offsets)
        return set(rows_np.tolist())

    def verify(self, hidden_states: torch.Tensor, input_batch: InputBatch, req_states: Any) -> OmniSamplingOutput:
        """Sample row 0 of every request and, where its frame equals the draft, row 1 too."""
        batch, self.batch = self.batch, None
        first = first_logit_batch(input_batch)
        output = self.sampler.base_sampler(self.model.compute_logits(hidden_states[first.logits_indices]), first)
        counts = torch.ones(input_batch.num_reqs, dtype=torch.int32, device=hidden_states.device)
        sampled = output.sampled_token_ids
        if batch is not None:
            bonus_hidden = hidden_states[batch.starts + 1]
            bonus = self.sampler.base_sampler(
                self.model.compute_logits(bonus_hidden),
                select_rows(input_batch, batch.rows_np, batch.rows, batch.starts + 1),
            ).sampled_token_ids
            tokens = torch.cat((sampled[batch.rows, 0], bonus[:, 0]))
            codes = self._predict_codes(
                self.fast_ar, torch.cat((hidden_states[batch.starts], bonus_hidden)), tokens, batch.uniforms
            )
            size = len(batch.req_ids)
            valid = self.model.mtp_frame_valid(tokens)
            valid[:size] &= self.model.mtp_frame_valid(input_batch.input_ids[batch.starts])
            accepted = (
                batch.usable
                & valid[:size]
                & (tokens[:size] == batch.tokens)
                & (codes[:size] == batch.codes).all(dim=1)
            )
            valid[size:] &= accepted
            self.verified = VerifiedFrames(batch, accepted, codes, valid, self._embed_frames(tokens, codes))
            counts[batch.rows] += accepted.to(counts.dtype)
            sampled = torch.cat((sampled, torch.full_like(sampled, -1)), dim=1)
            sampled[batch.rows, 1] = bonus[:, 0]
            mtp = self.state._mtp_state
            for req_id, offset, kept in zip(batch.req_ids, batch.offsets, accepted.tolist(), strict=True):
                if not kept:
                    mtp._mtp_generators[req_id].set_offset(offset)
                    mtp._talker_inputs[req_id].length -= 1
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            counts,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            req_states.prefill_len.gpu,
        )
        output = replace(output, sampled_token_ids=sampled, num_sampled=num_sampled, num_rejected=num_rejected)
        return OmniSamplingOutput(output, num_sampled, num_rejected)

    def consume_post_sample(
        self, mtp_state: MTPState, input_batch: InputBatch, multimodal_outputs: dict[str, Any]
    ) -> set[int]:
        """Publish the verified frames and keep the last one of each request as its next input."""
        verified, self.verified = self.verified, None
        if verified is None:
            return set()
        batch, size = verified.batch, len(verified.batch.req_ids)
        targets = torch.cat((batch.starts, batch.starts + 1))
        multimodal_outputs["codes"]["audio"][targets] = verified.codes
        multimodal_outputs["meta"]["codec_frame_valid"][targets] = verified.valid
        last = torch.where(verified.accepted[:, None], verified.embeds[size:], verified.embeds[:size])
        mtp_state.embeds[input_batch.idx_mapping[batch.rows].long()] = last.to(mtp_state.embeds.dtype)
        for slot, req_id in zip(batch.slots, batch.req_ids, strict=True):
            mtp_state.ready[slot] = req_id
            mtp_state.mark_settled(slot, req_id)
        return set(batch.rows_np.tolist())

    def reserve_audio_drafts(
        self, state: OmniModelState, input_batch: InputBatch, num_sampled: torch.Tensor, width: int
    ) -> tuple[torch.Tensor, int] | None:
        """Reserve row 1 of the next step for seeded requests whose next input is a frame."""
        for req_id in input_batch.req_ids:
            self.pending.pop(req_id, None)
        if width == 0 or any(is_warmup_request(req_id) for req_id in input_batch.req_ids):
            return None
        req_states = self.sampler.base_sampler.req_states
        picked = []
        for row, req_id in enumerate(input_batch.req_ids):
            slot = int(input_batch.idx_mapping_np[row])
            if state._mtp_state.ready.get(slot) == req_id and self._find_generator(req_id, slot) is not None:
                max_tokens = state.intermediate_buffer.buffers[slot]["sampling_params"].max_tokens
                limit = min(self.max_model_len, int(req_states.prompt_len.np[slot]) + max_tokens)
                picked.append((row, slot, limit))
        if not picked:
            return None
        rows, slots, limits = async_tensor_h2d(
            np.asarray(picked).T, dtype=torch.long, device=num_sampled.device
        )
        last = input_batch.logits_indices[input_batch.cu_num_logits[rows].long()]
        anchors = input_batch.positions[last] + num_sampled[rows]
        is_frame = self.model.mtp_frame_valid(req_states.last_sampled_tokens[slots].reshape(-1))
        anchors = torch.where((num_sampled[rows] > 0) & is_frame & (anchors + 2 < limits), anchors, -1)
        for (row, _, _), anchor in zip(picked, anchors.unbind(), strict=True):
            self.pending[input_batch.req_ids[row]] = anchor
        return rows, self.model._semantic_begin_id
