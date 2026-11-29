"""Continuous batching for MOSS-Audio / MOSS-Music generation.

Several prompts decode together: one forward pass per step for every active
sequence, so the 16 GB of language-model weights are read once per step for
the whole batch instead of once per sequence. New prompts are prefilled
together (left-padded, with their audio packed into shared encoder batches) and
then join the running batch; finished sequences leave it at once.

Each sequence keeps its own positions (RoPE offsets start at 0 for every row)
and its padding is masked out, so a row computes the same function as a
single-sequence run. A batch of one takes exactly the single-sequence path of
``Model._generate_tokens`` (same prefill chunks, causal masks, cache layout and
sampling arithmetic), so its tokens are bit-identical to it. Rows of larger
batches can differ in the last bits, because matrix kernels for a different
number of rows accumulate in a different order.

Usage::

    gen = BatchGenerator(model, max_batch=8)
    gen.insert(GenerationRequest(uid=..., processed=..., max_tokens=...))
    while gen.has_work:
        for event in gen.step():
            ...  # GenerationEvent(uid, token, finish_reason)
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

import mlx.core as mx

from mlx_audio.lm.models.base import create_causal_mask
from mlx_audio.lm.models.cache import BatchKVCache, create_attention_mask
from mlx_audio.lm.sample_utils import (
    apply_min_p,
    apply_top_k,
    apply_top_p,
    categorical_sampling,
)

from .processor import ProcessorOutput


@dataclass
class GenerationRequest:
    """One prompt to generate from.

    ``processed`` is the processor output (token ids and mel features); its
    embeddings are computed only when the request is admitted, so queued
    requests hold no activations. ``logits_processors`` are callables
    ``(history, logits) -> logits`` as made by
    ``mlx_audio.lm.sample_utils.make_logits_processors``; ``history`` is the
    prompt ids followed by the generated tokens. ``seed`` gives the row its own
    random stream, so its samples do not depend on the other rows.
    """

    uid: Any
    processed: ProcessorOutput
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    logits_processors: Sequence[Callable[[mx.array, mx.array], mx.array]] = ()
    seed: Optional[int] = None

    @property
    def prompt_tokens(self) -> int:
        return int(self.processed.input_ids.shape[0])

    @property
    def span(self) -> int:
        """Most cache positions this sequence can occupy."""
        return self.prompt_tokens + int(self.max_tokens)


@dataclass
class GenerationEvent:
    """``token`` is a generated token (None when the sequence ended without
    one); ``finish_reason`` is ``"stop"`` (end-of-sequence token, not emitted),
    ``"length"`` (``max_tokens`` reached) or None while it continues."""

    uid: Any
    token: Optional[int]
    finish_reason: Optional[str] = None


@dataclass
class _Row:
    request: GenerationRequest
    history: Optional[mx.array] = None
    key: Optional[mx.array] = None
    last: int = 0
    generated: int = 0
    cancelled: bool = False


class _RowCache(BatchKVCache):
    """``BatchKVCache`` that keeps the single-sequence masks while no row is
    padded (``"causal"`` / ``None`` instead of an explicit boolean array)."""

    def __init__(self, left_padding: List[int]):
        super().__init__(left_padding)
        self.padded = any(left_padding)

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        if not self.padded:
            return create_attention_mask(
                N, self._idx, return_array, kwargs.get("window_size")
            )
        return create_causal_mask(
            N,
            offset=self._idx,
            left_padding=self.left_padding,
            window_size=kwargs.get("window_size"),
        )

    def filter(self, batch_indices):
        super().filter(batch_indices)
        self.padded = bool(mx.max(self.left_padding).item() > 0)

    def extend(self, other):
        super().extend(other)
        self.padded = bool(mx.max(self.left_padding).item() > 0)


class BatchGenerator:
    """Continuous-batching generator for a MOSS ``Model``.

    Args:
        model: the loaded MOSS-Audio / MOSS-Music ``Model``.
        max_batch: most sequences decoding at once.
        max_kv_tokens: cache budget in token positions. The batch cache holds
            ``rows x longest row`` positions, so a prompt is admitted only
            while ``rows x max(prompt + max_tokens)`` stays within it. ``None``
            means the model context, i.e. the cache of one full-context
            sequence. A prompt alone in the batch is always admitted.
        prefill_step_size: positions per prefill chunk for one row (the
            single-sequence chunk size).
        prefill_tokens: most positions (rows x columns) in one prefill
            forward pass; larger groups use shorter chunks.
    """

    def __init__(
        self,
        model,
        *,
        max_batch: int = 8,
        max_kv_tokens: Optional[int] = None,
        prefill_step_size: int = 1024,
        prefill_tokens: int = 8192,
    ):
        self.model = model
        self.max_batch = max(1, int(max_batch))
        self.max_kv_tokens = int(
            max_kv_tokens
            if max_kv_tokens is not None
            else model.config.language_config.max_position_embeddings
        )
        self.prefill_step_size = max(1, int(prefill_step_size))
        self.prefill_tokens = max(1, int(prefill_tokens))
        self.eos_token_id = model.config.eos_token_id
        self.pending: Deque[GenerationRequest] = deque()
        self.rows: List[_Row] = []
        self.cache: Optional[List[_RowCache]] = None

    # ------------------------------------------------------------------ queue

    @property
    def has_work(self) -> bool:
        return bool(self.pending or self.rows)

    def insert(self, request: GenerationRequest) -> None:
        if request.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.pending.append(request)

    def cancel(self, uid) -> None:
        """Drop a queued or running sequence; it emits no further events."""
        self.pending = deque(r for r in self.pending if r.uid != uid)
        for row in self.rows:
            if row.request.uid == uid:
                row.cancelled = True

    # ------------------------------------------------------------------ steps

    def step(self) -> List[GenerationEvent]:
        """Admit and prefill waiting prompts if any fit, else decode one token
        for every running sequence."""
        self._drop_cancelled()
        group = self._admit()
        if group:
            return self._prefill(group)
        if self.rows:
            return self._decode()
        return []

    def _admit(self) -> List[GenerationRequest]:
        group: List[GenerationRequest] = []
        span = max((r.request.span for r in self.rows), default=0)
        while self.pending and len(self.rows) + len(group) < self.max_batch:
            candidate = self.pending[0]
            rows = len(self.rows) + len(group) + 1
            new_span = max(span, candidate.span)
            if rows > 1 and rows * new_span > self.max_kv_tokens:
                break
            group.append(self.pending.popleft())
            span = new_span
        return group

    def _prefill(self, group: List[GenerationRequest]) -> List[GenerationEvent]:
        model = self.model
        prepared = model._build_prompt_embeddings_batch(
            [request.processed for request in group]
        )
        lengths = [int(ids.shape[0]) for ids, _, _, _ in prepared]
        width = max(lengths)
        pads = [width - n for n in lengths]
        hidden = prepared[0][1].shape[-1]
        dtype = prepared[0][1].dtype
        num_deepstack = max(
            (len(ds) for _, _, ds, _ in prepared if ds is not None), default=0
        )

        def left_pad(x, pad):
            if pad == 0:
                return x
            return mx.concatenate([mx.zeros((1, pad, hidden), dtype=x.dtype), x], 1)

        ids = mx.stack(
            [mx.pad(ids, (pad, 0)) for (ids, _, _, _), pad in zip(prepared, pads)]
        )
        embeds = mx.concatenate(
            [left_pad(e, pad) for (_, e, _, _), pad in zip(prepared, pads)]
        )
        deepstack = None
        if num_deepstack:
            deepstack = []
            for layer in range(num_deepstack):
                parts = []
                for (_, _, ds, n), pad in zip(prepared, pads):
                    if ds is None:
                        parts.append(mx.zeros((1, width, hidden), dtype=dtype))
                    else:
                        parts.append(left_pad(ds[layer], pad))
                deepstack.append(mx.concatenate(parts))

        cache = [_RowCache(pads) for _ in range(len(model.layers))]
        rows = len(group)
        step = max(1, min(self.prefill_step_size, self.prefill_tokens // rows))

        def forward(start, end):
            return model(
                ids[:, start:end],
                cache=cache,
                input_embeddings=embeds[:, start:end],
                deepstack_embeddings=(
                    [d[:, start:end] for d in deepstack]
                    if deepstack is not None
                    else None
                ),
            )

        processed = 0
        while width - processed > 1:
            n = min(step, width - processed - 1)
            forward(processed, processed + n)
            mx.eval([c.state for c in cache])
            processed += n
            mx.clear_cache()
        logits = forward(processed, width)[:, -1, :]

        new_rows = []
        for request, (prompt_ids, _, _, _) in zip(group, prepared):
            row = _Row(request=request)
            if request.logits_processors:
                row.history = prompt_ids
            if request.seed is not None:
                row.key = mx.random.key(request.seed)
            new_rows.append(row)
        tokens = self._sample(new_rows, logits)

        if self.cache is None:
            self.cache = cache
        else:
            # one layer at a time, so the old and the joined copy of the whole
            # cache never coexist
            for mine, other in zip(self.cache, cache):
                mine.extend(other)
                mx.eval(mine.keys, mine.values)
        self.rows.extend(new_rows)
        return self._advance(new_rows, tokens)

    def _decode(self) -> List[GenerationEvent]:
        inputs = mx.array([[row.last] for row in self.rows], dtype=mx.int32)
        logits = self.model(inputs, cache=self.cache)[:, -1, :]
        return self._advance(self.rows, self._sample(self.rows, logits))

    # ------------------------------------------------------------------ sampling

    def _sample(self, rows: List[_Row], logits: mx.array) -> List[int]:
        if any(row.request.logits_processors for row in rows):
            processed = []
            for index, row in enumerate(rows):
                row_logits = logits[index : index + 1]
                for processor in row.request.logits_processors:
                    row_logits = processor(row.history, row_logits)
                processed.append(row_logits)
            logits = mx.concatenate(processed, axis=0)
        if len(rows) == 1:
            # the single-sequence arithmetic of Model._generate_tokens
            logprobs = logits - mx.logsumexp(logits, keepdims=True)
        else:
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        if all(row.request.temperature == 0 for row in rows):
            tokens = mx.argmax(logprobs, axis=-1)
        else:
            tokens = mx.concatenate(
                [
                    self._sample_row(row, logprobs[index : index + 1])
                    for index, row in enumerate(rows)
                ]
            )
        mx.eval(tokens)
        return tokens.tolist()

    @staticmethod
    def _sample_row(row: _Row, logprobs: mx.array) -> mx.array:
        request = row.request
        if request.temperature == 0:
            return mx.argmax(logprobs, axis=-1)
        # same filter order as mlx_audio.lm.sample_utils.make_sampler
        if 0 < request.top_p < 1.0:
            logprobs = apply_top_p(logprobs, request.top_p)
        if request.min_p != 0.0:
            logprobs = apply_min_p(logprobs, request.min_p, 1)
        if request.top_k > 0:
            logprobs = apply_top_k(logprobs, request.top_k)
        if row.key is None:
            return categorical_sampling(logprobs, request.temperature)
        row.key, key = mx.random.split(row.key)
        return mx.random.categorical(logprobs * (1 / request.temperature), key=key)

    # ------------------------------------------------------------------ bookkeeping

    def _advance(self, rows: List[_Row], tokens: List[int]) -> List[GenerationEvent]:
        events = []
        for row, token in zip(rows, tokens):
            if row.cancelled:
                continue
            request = row.request
            if token == self.eos_token_id:
                events.append(GenerationEvent(request.uid, None, "stop"))
                row.cancelled = True
                continue
            row.generated += 1
            row.last = token
            if row.history is not None:
                row.history = mx.concatenate(
                    [row.history, mx.array([token], dtype=row.history.dtype)]
                )
            if row.generated >= request.max_tokens:
                events.append(GenerationEvent(request.uid, token, "length"))
                row.cancelled = True
            else:
                events.append(GenerationEvent(request.uid, token))
        self._drop_cancelled()
        return events

    def _drop_cancelled(self) -> None:
        keep = [i for i, row in enumerate(self.rows) if not row.cancelled]
        if len(keep) == len(self.rows):
            return
        self.rows = [self.rows[i] for i in keep]
        if not self.rows:
            self.cache = None
            mx.clear_cache()
            return
        indices = mx.array(keep, dtype=mx.int32)
        for c in self.cache:
            c.filter(indices)
            mx.eval(c.keys, c.values)

    def stats(self) -> Dict[str, int]:
        return {
            "running": len(self.rows),
            "waiting": len(self.pending),
            "cache_positions": (
                len(self.rows) * self.cache[0].size() if self.cache else 0
            ),
        }
