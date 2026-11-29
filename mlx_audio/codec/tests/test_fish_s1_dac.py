import threading
import unittest

import mlx.core as mx
from mlx.utils import tree_flatten

from ..models.fish_s1_dac.fish_s1_dac import (
    DAC,
    DownsampleResidualVectorQuantize,
    Identity,
    ModelArgs,
    WindowLimitedTransformer,
)


def _tiny_streaming_dac(block_size: int = 64, semantic_codebook_size: int = 32) -> DAC:
    mx.random.seed(0)
    quantizer = DownsampleResidualVectorQuantize(
        input_dim=16,
        n_codebooks=2,
        codebook_dim=4,
        codebook_size=16,
        semantic_codebook_size=semantic_codebook_size,
        downsample_factor=(2,),
        pre_module=Identity(),
        post_module=WindowLimitedTransformer(
            causal=True,
            window_size=4,
            input_dim=16,
            config=ModelArgs(
                block_size=block_size,
                n_layer=2,
                n_head=2,
                dim=16,
                intermediate_size=32,
                head_dim=8,
            ),
        ),
    )
    return DAC(
        encoder_dim=4,
        encoder_rates=[2, 2],
        latent_dim=16,
        decoder_dim=16,
        decoder_rates=[2, 2],
        quantizer=quantizer,
        sample_rate=44100,
        causal=True,
        encoder_transformer_layers=[0, 0],
        decoder_transformer_layers=[0, 0],
        transformer_general_config=lambda **kw: None,
    )


def _random_codes(frames: int) -> mx.array:
    mx.random.seed(1)
    semantic = mx.random.randint(0, 32, (1, 1, frames))
    residual = mx.random.randint(0, 16, (1, 2, frames))
    return mx.concatenate([semantic, residual], axis=1)


def _stream(model: DAC, codes: mx.array, chunk: int) -> mx.array:
    model.reset_streaming_state()
    chunks = [
        model.streaming_step(codes[:, :, start : start + chunk])
        for start in range(0, codes.shape[-1], chunk)
    ]
    return mx.concatenate(chunks, axis=-1)


def _tiny_encoding_dac(block_size: int = 4096) -> DAC:
    """Encode side with both windowed transformers: the encoder's (window 512,
    as in the real codec) and the quantizer's pre_module (window 4)."""
    mx.random.seed(0)

    def window(dim: int, size: int) -> WindowLimitedTransformer:
        return WindowLimitedTransformer(
            causal=True,
            window_size=size,
            input_dim=dim,
            config=ModelArgs(
                block_size=block_size,
                n_layer=2,
                n_head=2,
                dim=dim,
                intermediate_size=2 * dim,
                head_dim=dim // 2,
            ),
        )

    quantizer = DownsampleResidualVectorQuantize(
        input_dim=16,
        n_codebooks=2,
        codebook_dim=4,
        codebook_size=16,
        semantic_codebook_size=32,
        downsample_factor=(2,),
        pre_module=window(16, 4),
        post_module=Identity(),
    )
    return DAC(
        encoder_dim=32,
        encoder_rates=[2, 2],
        latent_dim=16,
        decoder_dim=16,
        decoder_rates=[2, 2],
        quantizer=quantizer,
        sample_rate=44100,
        causal=True,
        encoder_transformer_layers=[0, 2],
        decoder_transformer_layers=[0, 0],
        transformer_general_config=lambda **kw: ModelArgs(
            block_size=block_size,
            n_layer=kw["n_layer"],
            n_head=kw["n_head"],
            dim=kw["dim"],
            intermediate_size=kw["intermediate_size"],
            head_dim=kw["dim"] // kw["n_head"],
        ),
    )


def _random_audio(samples: int) -> mx.array:
    mx.random.seed(2)
    return mx.random.normal((1, 1, samples)) * 0.3


def _seconds(model: DAC, frames: int) -> float:
    """chunk_seconds that gives chunks of this many codec frames."""
    return frames * model.frame_length / model.sample_rate


class TestFishS1DAC(unittest.TestCase):
    def test_tiny_encode_decode(self):
        quantizer = DownsampleResidualVectorQuantize(
            input_dim=16,
            n_codebooks=2,
            codebook_dim=4,
            codebook_size=16,
            semantic_codebook_size=32,
            downsample_factor=(2,),
            pre_module=Identity(),
            post_module=Identity(),
        )

        model = DAC(
            encoder_dim=4,
            encoder_rates=[2, 2],
            latent_dim=16,
            decoder_dim=16,
            decoder_rates=[2, 2],
            quantizer=quantizer,
            sample_rate=44100,
            causal=True,
            encoder_transformer_layers=[0, 0],
            decoder_transformer_layers=[0, 0],
            transformer_general_config=lambda **kw: None,
        )

        audio = mx.zeros((1, 1, 128), dtype=mx.float32)
        indices, feature_lengths = model.encode(audio)
        self.assertEqual(indices.shape[0], 1)
        self.assertEqual(indices.shape[1], 3)  # semantic + residual quantizers

        decoded, decoded_lengths = model.decode(indices, feature_lengths)
        self.assertEqual(tuple(decoded.shape), (1, 1, 128))
        self.assertEqual(int(decoded_lengths[0]), 128)

        z_q = model.encode_zq(audio)
        self.assertEqual(tuple(z_q.shape), (1, 16, 16))
        recon = model.decode_zq(z_q)
        self.assertEqual(tuple(recon.shape), (1, 1, 128))

    def test_streaming_step_matches_full_decode(self):
        # CPU float32 keeps results independent of shape-dependent GPU kernels.
        with mx.stream(mx.cpu):
            model = _tiny_streaming_dac()
            codes = _random_codes(23)
            full, _ = model.decode(codes, mx.array([23]))

            for chunk in (1, 2, 5, 23):
                streamed = _stream(model, codes, chunk)
                self.assertEqual(streamed.shape, full.shape)
                self.assertLess(mx.abs(streamed - full).max().item(), 1e-5, chunk)

    def test_streaming_state_resets_between_streams(self):
        with mx.stream(mx.cpu):
            model = _tiny_streaming_dac()
            codes = _random_codes(9)
            first = _stream(model, codes, 3)
            second = _stream(model, codes, 3)
            self.assertLess(mx.abs(first - second).max().item(), 1e-6)

    def test_streaming_continues_past_rope_table(self):
        # A stream longer than block_size rebases RoPE positions onto the
        # cached window; with float32 tables that matches a larger table.
        with mx.stream(mx.cpu):
            codes = _random_codes(40)
            reference, _ = _tiny_streaming_dac(block_size=64).decode(
                codes, mx.array([40])
            )
            streamed = _stream(_tiny_streaming_dac(block_size=12), codes, 3)
            self.assertLess(mx.abs(streamed - reference).max().item(), 1e-4)

    def test_streaming_rejects_chunk_larger_than_rope_table(self):
        with mx.stream(mx.cpu):
            model = _tiny_streaming_dac(block_size=12)
            model.reset_streaming_state()
            with self.assertRaises(ValueError):
                model.streaming_step(_random_codes(13))

    def test_folded_kernels_match_and_refold_after_new_weights(self):
        with mx.stream(mx.cpu):
            codes = _random_codes(9)
            audio = mx.random.normal((1, 1, 128))
            model = _tiny_streaming_dac()
            unfolded, _ = model.decode(codes, mx.array([9]))
            unfolded_zq = model.encode_zq(audio)
            model.fold_weight_norm()
            folded, _ = model.decode(codes, mx.array([9]))
            self.assertTrue(mx.array_equal(folded, unfolded).item())
            self.assertTrue(mx.array_equal(model.encode_zq(audio), unfolded_zq).item())

            scaled = [
                (k, v * 1.5 if k.endswith("weight_g") else v)
                for k, v in tree_flatten(model.parameters())
            ]
            model.load_weights(scaled)
            model.fold_weight_norm()
            fresh = _tiny_streaming_dac()
            fresh.load_weights(scaled)
            refolded, _ = model.decode(codes, mx.array([9]))
            expected, _ = fresh.decode(codes, mx.array([9]))
            self.assertGreater(mx.abs(refolded - folded).max().item(), 1e-3)
            self.assertTrue(mx.array_equal(refolded, expected).item())

    def test_folded_codec_decodes_on_another_thread(self):
        # Folded kernels are shared across threads, which each decode on their
        # own stream; a lazy kernel would be bound to the folding thread.
        model = _tiny_streaming_dac()
        codes = _random_codes(9)
        mx.eval(model.parameters(), codes)
        model.fold_weight_norm()
        errors = []

        def decode():
            try:
                with mx.stream(mx.new_stream(mx.default_device())):
                    mx.eval(model.decode(codes, mx.array([9]))[0])
            except Exception as error:
                errors.append(error)

        worker = threading.Thread(target=decode)
        worker.start()
        worker.join()
        self.assertEqual(errors, [])

    def test_folded_codec_compiles_with_captured_state(self):
        model = _tiny_streaming_dac()
        codes = _random_codes(9)
        mx.eval(model.parameters(), codes)
        model.fold_weight_norm()
        lengths = mx.array([9])
        compiled = mx.compile(
            lambda c: model.decode(c, lengths)[0], inputs=model, outputs=model
        )
        self.assertTrue(
            mx.allclose(compiled(codes), model.decode(codes, lengths)[0], atol=1e-5)
        )

    def test_checkpoint_causal_masks_are_dropped(self):
        # PyTorch checkpoints carry square causal-mask buffers. A strict load
        # fails if one survives sanitize or the model still expects one.
        model = _tiny_streaming_dac()
        weights = dict(tree_flatten(model.parameters()))
        weights["quantizer.post_module.causal_mask"] = mx.ones((64, 64), dtype=mx.bool_)
        model.load_weights(list(model.sanitize(weights).items()), strict=True)


    def test_chunked_encode_matches_full_encode(self):
        # 4100 samples: 1025 encoder frames, past the 512-frame window, and
        # padded to whole frames. Chunks of 1, 7 and 64 frames.
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            audio = _random_audio(4100)
            full, full_lens = model.encode(audio, chunk_seconds=None)
            for frames in (1, 7, 64):
                chunked, lens = model.encode(
                    audio, chunk_seconds=_seconds(model, frames)
                )
                self.assertEqual(chunked.shape, full.shape)
                self.assertTrue(mx.array_equal(chunked, full).item(), frames)
                self.assertTrue(mx.array_equal(lens, full_lens).item())

    def test_chunked_encoder_latents_match_full(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            audio = _random_audio(4096)
            full = model.encoder(audio)
            for module in model._encode_stateful_modules():
                module.reset_state()
            pieces = [
                model.encoder.step(audio[..., s : s + 256]) for s in range(0, 4096, 256)
            ]
            chunked = mx.concatenate(pieces, axis=-1)
            self.assertEqual(chunked.shape, full.shape)
            self.assertLess(mx.abs(chunked - full).max().item(), 1e-5)

    def test_short_input_encodes_in_one_pass(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            audio = _random_audio(1000)
            one_pass, _ = model.encode(audio, chunk_seconds=None)
            default, _ = model.encode(audio, chunk_seconds=_seconds(model, 63))
            self.assertTrue(mx.array_equal(one_pass, default).item())

    def test_chunked_encode_continues_past_rope_table(self):
        # 1025 encoder frames through a 600-row RoPE table: positions rebase
        # onto the cached window, which matches a table that covers them.
        with mx.stream(mx.cpu):
            audio = _random_audio(4100)
            reference, _ = _tiny_encoding_dac(block_size=4096).encode(
                audio, chunk_seconds=None
            )
            chunked, _ = _tiny_encoding_dac(block_size=600).encode(
                audio, chunk_seconds=_seconds(_tiny_encoding_dac(), 4)
            )
            self.assertTrue(mx.array_equal(chunked, reference).item())

    def test_chunked_encode_leaves_streaming_decode_state(self):
        with mx.stream(mx.cpu):
            model = _tiny_streaming_dac()
            codes = _random_codes(12)
            reference = _stream(model, codes, 3)
            model.reset_streaming_state()
            first = model.streaming_step(codes[:, :, :6])
            model.encode(_random_audio(600), chunk_seconds=_seconds(model, 2))
            second = model.streaming_step(codes[:, :, 6:])
            streamed = mx.concatenate([first, second], axis=-1)
            self.assertLess(mx.abs(streamed - reference).max().item(), 1e-6)

    def test_chunked_encode_state_resets_between_calls(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            audio = _random_audio(2048)
            seconds = _seconds(model, 5)
            first, _ = model.encode(audio, chunk_seconds=seconds)
            second, _ = model.encode(audio, chunk_seconds=seconds)
            self.assertTrue(mx.array_equal(first, second).item())

    def test_chunked_encode_matches_full_with_fewer_quantizers(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            audio = _random_audio(2048)
            full, _ = model.encode(audio, n_quantizers=1, chunk_seconds=None)
            chunked, _ = model.encode(
                audio, n_quantizers=1, chunk_seconds=_seconds(model, 9)
            )
            self.assertEqual(full.shape[1], 2)
            self.assertTrue(mx.array_equal(chunked, full).item())

    def test_one_pass_rejects_input_past_rope_table(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac(block_size=600)
            with self.assertRaises(ValueError):
                model.encode(_random_audio(4100), chunk_seconds=None)

    def test_streaming_state_does_not_keep_its_source(self):
        # Buffers and caches are copies of the kept tail, not views that
        # would hold each chunk's whole activations until the next chunk.
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            model.fold_weight_norm()  # else each step re-materializes kernels
            audio = _random_audio(2048)
            mx.eval(model.parameters(), audio)
            stateful = model._encode_stateful_modules()
            for module in stateful:
                module.reset_state()
            base = mx.get_active_memory()
            codes = model.quantizer.encode_step(model.encoder.step(audio))
            state = [m._buffer for m in stateful if getattr(m, "_buffer", None) is not None]
            state += [t for m in stateful if getattr(m, "_cache", None) for kv in m._cache for t in kv]
            mx.eval(codes, state)
            del codes
            held = mx.get_active_memory() - base
            kept = sum(t.nbytes for t in state)
            for module in stateful:
                module.reset_state()
            # One 32-channel activation of the chunk alone is 256 KiB.
            self.assertLess(held, kept + 64 * 1024)

    def test_concurrent_chunked_encodes_match(self):
        model = _tiny_encoding_dac()
        audio = _random_audio(4100)
        seconds = _seconds(model, 3)
        with mx.stream(mx.cpu):
            reference, _ = model.encode(audio, chunk_seconds=None)
        mx.eval(model.parameters(), audio, reference)
        results = [None] * 4

        def run(i):
            with mx.stream(mx.cpu):
                codes, _ = model.encode(audio, chunk_seconds=seconds)
                mx.eval(codes)
                results[i] = codes

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for codes in results:
            self.assertTrue(mx.array_equal(codes, reference).item())

    def test_chunked_encode_past_rope_table_ignores_chunk_size(self):
        # Past the table the encode side continues it at absolute positions,
        # so the codes do not depend on chunk_seconds.
        with mx.stream(mx.cpu):
            audio = _random_audio(4100)
            model = _tiny_encoding_dac(block_size=600)
            first, _ = model.encode(audio, chunk_seconds=_seconds(model, 3))
            second, _ = model.encode(audio, chunk_seconds=_seconds(model, 11))
            self.assertTrue(mx.array_equal(first, second).item())

    def test_continued_rope_rows_match_table_and_its_rounding(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac(block_size=4096)
            tf = model.encoder.block[2].block[5]
            full = tf.freqs_cis
            for bf16 in (False, True):
                table = full[:600]
                if bf16:
                    table = table.astype(mx.bfloat16).astype(mx.float32)
                tf.freqs_cis = table
                tf.reset_state()
                rows = tf._rope_rows(590, 700)
                self.assertTrue(mx.array_equal(rows[:10], table[590:]).item())
                expected = full[600:700]
                if bf16:
                    expected = expected.astype(mx.bfloat16).astype(mx.float32)
                tol = 1e-2 if bf16 else 1e-4
                self.assertLess(mx.abs(rows[10:] - expected).max().item(), tol)
                if bf16:
                    back = rows.astype(mx.bfloat16).astype(mx.float32)
                    self.assertTrue(mx.array_equal(back, rows).item())

    def test_up_to_two_chunks_encode_in_one_pass(self):
        # 257 frames with 200-frame chunks: chunked, the padded last chunk
        # would cost two whole chunks, so it runs in one pass.
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            model.quantizer.post_module = WindowLimitedTransformer(
                causal=True,
                window_size=4,
                input_dim=16,
                config=ModelArgs(
                    block_size=8, n_layer=1, n_head=2, dim=16,
                    intermediate_size=32, head_dim=8,
                ),
            )
            audio = _random_audio(4100)
            one_pass, _ = model.encode(audio, chunk_seconds=None)
            default, _ = model.encode(audio, chunk_seconds=_seconds(model, 200))
            self.assertTrue(mx.array_equal(one_pass, default).item())
            # The 8-row post_module table did not matter: encoding never
            # builds the decode side, which the full quantizer call does.
            with self.assertRaises(ValueError):
                model.quantizer(model.encoder(audio[..., :4096]))

    def test_one_pass_past_rope_table_falls_back_to_chunks(self):
        with mx.stream(mx.cpu):
            audio = _random_audio(4100)
            reference, _ = _tiny_encoding_dac(block_size=4096).encode(
                audio, chunk_seconds=None
            )
            model = _tiny_encoding_dac(block_size=600)
            codes, _ = model.encode(audio, chunk_seconds=_seconds(model, 200))
            self.assertTrue(mx.array_equal(codes, reference).item())

    def test_quantizer_encode_matches_call_codes(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            z = model.encoder(_random_audio(2048))
            for n in (None, 1):
                self.assertTrue(
                    mx.array_equal(
                        model.quantizer.encode(z, n_quantizers=n),
                        model.quantizer(z, n_quantizers=n).codes,
                    ).item()
                )

    def test_chunked_encode_restores_module_flags(self):
        with mx.stream(mx.cpu):
            model = _tiny_encoding_dac()
            model.encode(_random_audio(2048), chunk_seconds=_seconds(model, 5))
            for module in model._encode_stateful_modules():
                self.assertFalse(module.eager_state)
                self.assertFalse(getattr(module, "extend_rope", False))

if __name__ == "__main__":
    unittest.main()
