"""RoPE angles are an elementwise product, exact in FP32 whatever MLX_ENABLE_TF32 says.

The Qwen3-TTS talker and Ming (bailingmm) 3D rotary embeddings used to compute
position * inv_freq as a K=1 matmul. On M5 GPUs a float32 matmul runs as TF32 by
default, which rounds both operands to a 10-bit mantissa: the angle error grows
with the position (0.93 rad at position 2047). The elementwise product is a
single correctly rounded FP32 multiply.
"""

import json
import os
import subprocess
import sys
import unittest

import mlx.core as mx
import numpy as np

from mlx_audio.tts.models.bailingmm.bailingmm import MingBailingMoe3DRotaryEmbedding
from mlx_audio.tts.models.qwen3_tts.talker import TalkerRotaryEmbedding

SEQ = 4096


def _positions(seq: int = SEQ) -> mx.array:
    t = np.arange(seq)
    # Distinct temporal / height / width rows so the M-RoPE interleave matters.
    return mx.array(np.stack([t, t // 7, (t * 3) % 1000])[:, None, :].astype(np.int32))


def _modules():
    return {
        "talker": TalkerRotaryEmbedding(
            128, base=1_000_000.0, mrope_section=[24, 20, 20]
        ),
        "ming": MingBailingMoe3DRotaryEmbedding(128, base=600_000.0),
    }


def _combine(name, module, freqs):
    if name == "talker":
        freqs = module.apply_interleaved_mrope(freqs, module.mrope_section)
    emb = mx.concatenate([freqs, freqs], axis=-1)
    return mx.cos(emb), mx.sin(emb)


def _reference(name, module, position_ids):
    """Angles in float64 from the module's own float32 inv_freq, rounded once."""
    inv = np.array(module._inv_freq.astype(mx.float32), dtype=np.float64)
    pos = np.array(position_ids, dtype=np.float64)
    freqs = mx.array((pos[..., None] * inv).astype(np.float32))
    return _combine(name, module, freqs)


def _old(name, module, position_ids):
    """The previous matmul formulation."""
    inv_freq = mx.broadcast_to(
        module._inv_freq[None, None, :, None].astype(mx.float32),
        (3, position_ids.shape[1], module._inv_freq.shape[0], 1),
    )
    pos = mx.expand_dims(position_ids.astype(mx.float32), axis=2)
    freqs = mx.swapaxes(inv_freq @ pos, 2, 3)
    return _combine(name, module, freqs)


def compare(device: str) -> dict:
    """Max |difference| of cos and sin: new vs float64 reference and new vs old."""

    def maxdiff(a, b):
        return max(mx.abs(u - v).max().item() for u, v in zip(a, b))

    out = {}
    with mx.stream(mx.gpu if device == "gpu" else mx.cpu):
        position_ids = _positions()
        x = mx.zeros((1, SEQ, 8), dtype=mx.float32)
        for name, module in _modules().items():
            new = module(x, position_ids)
            ref = _reference(name, module, position_ids)
            old = _old(name, module, position_ids)
            out[name] = {
                "vs_ref": maxdiff(new, ref),
                "vs_old": maxdiff(new, old),
                "old_vs_ref": maxdiff(old, ref),
            }
    return out


def _gpu_compare(tf32: str) -> dict:
    env = dict(os.environ, MLX_ENABLE_TF32=tf32)
    code = (
        "import json, sys; from mlx_audio.tts.tests.test_rope_angles import compare; "
        "print(json.dumps(compare('gpu')))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout.strip().splitlines()[-1])


class TestRopeAngles(unittest.TestCase):
    def test_bf16_output_dtype(self):
        x = mx.zeros((1, 4, 8), dtype=mx.bfloat16)
        for module in _modules().values():
            cos, sin = module(x, _positions(4))
            self.assertEqual(cos.dtype, mx.bfloat16)
            self.assertEqual(sin.dtype, mx.bfloat16)
            self.assertEqual(cos.shape[-2:], (4, 128))

    def test_two_dim_positions_broadcast(self):
        x = mx.zeros((1, 16, 8), dtype=mx.float32)
        pos2 = mx.arange(16)[None]
        pos3 = mx.broadcast_to(pos2[None], (3, 1, 16))
        for module in _modules().values():
            for a, b in zip(module(x, pos2), module(x, pos3)):
                self.assertTrue(mx.array_equal(a, b))

    def test_cpu_matches_float64_and_old_formulation(self):
        for name, diff in compare("cpu").items():
            self.assertEqual(diff["vs_ref"], 0.0, name)
            self.assertEqual(diff["vs_old"], 0.0, name)

    @unittest.skipUnless(mx.metal.is_available(), "needs Metal")
    def test_gpu_fp32_matches_old_bit_for_bit(self):
        for name, diff in _gpu_compare("0").items():
            self.assertEqual(diff["vs_ref"], 0.0, name)
            self.assertEqual(diff["vs_old"], 0.0, name)

    @unittest.skipUnless(mx.metal.is_available(), "needs Metal")
    def test_gpu_tf32_stays_exact(self):
        for name, diff in _gpu_compare("1").items():
            self.assertEqual(diff["vs_ref"], 0.0, name)


if __name__ == "__main__":
    unittest.main()
