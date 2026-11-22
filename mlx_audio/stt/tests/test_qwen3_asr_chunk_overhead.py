import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from mlx_audio.stt.models.qwen3_asr.config import AudioEncoderConfig, TextConfig
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import (
    Qwen3ASRModel,
    _merge_audio_features,
)
from mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner import (
    ForcedAlignerConfig,
    ForcedAlignerModel,
)

AUDIO = 7


def _loop_merge(inputs_embeds, input_ids, audio_features):
    """The previous per-token implementation, kept as the reference."""
    audio_features = audio_features.astype(inputs_embeds.dtype)
    b, l, h = inputs_embeds.shape
    positions = np.where(np.array(input_ids).reshape(-1) == AUDIO)[0]
    num = min(len(positions), audio_features.shape[0])
    if num == 0:
        return inputs_embeds
    flat = inputs_embeds.reshape(-1, h)
    rows, k = [], 0
    for i in range(flat.shape[0]):
        if k < num and i == positions[k]:
            rows.append(audio_features[k])
            k += 1
        else:
            rows.append(flat[i])
    return mx.stack(rows, axis=0).reshape(b, l, h)


class TestMergeAudioFeatures(unittest.TestCase):
    def test_bit_identical_to_the_per_token_loop(self):
        rng = np.random.default_rng(0)
        cases = [
            ([[1, 2] + [AUDIO] * 5 + [3]], 5),  # one prompt
            ([[AUDIO] * 3 + [4], [5] + [AUDIO] * 3], 6),  # batch of two
            ([[1] + [AUDIO] * 4 + [2]], 2),  # fewer features than tokens
            ([[1, 2, 3]], 4),  # no audio token
        ]
        for ids, num_features in cases:
            with self.subTest(ids=ids):
                ids = mx.array(ids)
                embeds = mx.array(rng.standard_normal((*ids.shape, 8)), mx.float16)
                feats = mx.array(rng.standard_normal((num_features, 8)), mx.float32)
                out = _merge_audio_features(embeds, ids, feats, AUDIO)
                ref = _loop_merge(embeds, ids, feats)
                self.assertEqual(out.dtype, ref.dtype)
                self.assertTrue(mx.array_equal(out, ref).item())

    def test_forced_aligner_forward_uses_the_merge(self):
        config = ForcedAlignerConfig(
            audio_config=AudioEncoderConfig(
                num_mel_bins=8,
                encoder_layers=1,
                encoder_attention_heads=2,
                encoder_ffn_dim=32,
                d_model=16,
                output_dim=16,
                downsample_hidden_size=8,
            ),
            text_config=TextConfig(
                vocab_size=16,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            ),
            classify_num=16,
            audio_token_id=AUDIO,
        )
        model = ForcedAlignerModel(config)
        ids = mx.array([[1, 2] + [AUDIO] * 4 + [3]])
        feats = mx.array(np.random.default_rng(1).standard_normal((4, 16)), mx.float32)
        model.get_audio_features = Mock(return_value=feats)

        logits = model(ids, input_features=mx.zeros((1, 8, 8)))

        embeds = _loop_merge(model.model.embed_tokens(ids), ids, feats)
        ref = model.lm_head(model.model(inputs_embeds=embeds, cache=None))
        self.assertTrue(mx.array_equal(logits, ref).item())


def _model():
    model = Qwen3ASRModel.__new__(Qwen3ASRModel)
    model.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=0))
    model._tokenizer = Mock()
    model._tokenizer.eos_token_id = 99
    model._tokenizer.convert_tokens_to_ids = Mock(return_value=-1)
    model._tokenizer.decode = lambda ids, skip_special_tokens=True: "x" * len(ids)
    model._feature_extractor = object()
    model._preprocess_audio = Mock(return_value=(mx.zeros((1, 1)), None, 4))
    model._build_prompt = Mock(return_value=mx.zeros((1, 9), mx.int32))
    model.get_audio_features = Mock(return_value=mx.zeros((4, 1)))
    model._build_inputs_embeds = Mock(return_value=mx.zeros((1, 9, 1)))
    return model


def _fake_generate_step(prompt, input_embeddings, prompt_progress_callback=None, **_):
    if prompt_progress_callback is not None:
        prompt_progress_callback(0, len(input_embeddings))
    for token in (10, 11, 99):
        yield token, None


class TestPreprocessOncePerChunk(unittest.TestCase):
    def test_generate(self):
        model = _model()
        with patch("mlx_audio.lm.generate.generate_step", _fake_generate_step):
            out = model.generate(
                np.zeros(32000), chunk_duration=1, min_chunk_duration=1
            )
        self.assertEqual(model._preprocess_audio.call_count, 2)
        self.assertEqual(model._build_prompt.call_count, 2)
        self.assertEqual(out.prompt_tokens, 18)
        self.assertEqual(out.generation_tokens, 4)

    def test_stream_transcribe(self):
        model = _model()
        with patch("mlx_audio.lm.generate.generate_step", _fake_generate_step):
            results = list(
                model.stream_transcribe(
                    np.zeros(32000), chunk_duration=1, min_chunk_duration=1
                )
            )
        self.assertEqual(model._preprocess_audio.call_count, 2)
        self.assertEqual(results[-1].prompt_tokens, 18)


if __name__ == "__main__":
    unittest.main()
