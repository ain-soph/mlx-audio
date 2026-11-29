import mlx.core as mx
import pytest

from mlx_audio.stt.models.moss_music import Model
from mlx_audio.stt.models.moss_music.batch import BatchGenerator, GenerationRequest
from mlx_audio.stt.tests.test_moss_music import make_processor, tiny_config


def tiny_model():
    mx.random.seed(3)
    cfg = tiny_config()
    cfg.eos_token_id = 255  # unlikely, so rows run to max_tokens
    model = Model(cfg)
    model._processor = make_processor(cfg)
    model._processor.tokenizer.offset = 50  # keep text ids inside the tiny vocabulary
    return model


def prompts(model):
    proc = model._processor
    mx.random.seed(5)
    return [
        proc(text="describe the audio", audio=mx.random.normal((16000,)) * 0.1),
        proc(text="hi", audio=mx.random.normal((40000,)) * 0.1),
        proc(text="no audio in this prompt at all"),
        proc(
            text="a <|audio_bos|><|AUDIO|><|audio_eos|> b <|audio_bos|><|AUDIO|><|audio_eos|>",
            audio=[mx.random.normal((9000,)) * 0.1, mx.random.normal((5000,)) * 0.1],
        ),
    ]


def single(model, processed, max_tokens, **kwargs):
    ids, embeds, deepstack, _ = model._build_prompt_embeddings(processed)
    out = []
    for token in model._generate_tokens(
        ids,
        embeds,
        deepstack,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=None,
        repetition_context_size=0,
        prefill_step_size=kwargs.get("prefill_step_size", 1024),
    ):
        if token == model.config.eos_token_id:
            break
        out.append(token)
    return out


def run(gen, insert_at=None):
    tokens, reasons, step = {}, {}, 0
    insert_at = insert_at or {}
    while gen.has_work or insert_at:
        for request in insert_at.pop(step, []):
            gen.insert(request)
        for event in gen.step():
            if event.token is not None:
                tokens.setdefault(event.uid, []).append(event.token)
            if event.finish_reason:
                reasons[event.uid] = event.finish_reason
        step += 1
    return tokens, reasons


def test_batch_of_one_is_the_single_sequence_path():
    model = tiny_model()
    for index, processed in enumerate(prompts(model)):
        gen = BatchGenerator(model, max_batch=1, prefill_step_size=4)
        gen.insert(GenerationRequest(index, processed, max_tokens=6))
        tokens, reasons = run(gen)
        assert tokens[index] == single(model, processed, 6, prefill_step_size=4)
        assert reasons[index] == "length"


@pytest.mark.parametrize("prefill_tokens", [8192, 16])
def test_batched_rows_match_single_sequences(prefill_tokens):
    model = tiny_model()
    items = prompts(model)
    expected = [single(model, processed, 7) for processed in items]
    gen = BatchGenerator(model, max_batch=8, prefill_tokens=prefill_tokens)
    for index, processed in enumerate(items):
        gen.insert(GenerationRequest(index, processed, max_tokens=7))
    tokens, _ = run(gen)
    assert [tokens[i] for i in range(len(items))] == expected


def test_rows_joining_and_leaving_a_running_batch():
    model = tiny_model()
    items = prompts(model)
    lengths = [9, 3, 6, 5]
    expected = [single(model, p, n) for p, n in zip(items, lengths)]
    gen = BatchGenerator(model, max_batch=3)
    requests = [GenerationRequest(i, p, max_tokens=n) for i, (p, n) in enumerate(zip(items, lengths))]
    tokens, reasons = run(gen, insert_at={0: requests[:2], 2: requests[2:]})
    assert [tokens[i] for i in range(len(items))] == expected
    assert set(reasons.values()) == {"length"}


def test_cache_budget_limits_admission():
    model = tiny_model()
    items = prompts(model)[:2]
    span = max(p.input_ids.shape[0] for p in items) + 4
    gen = BatchGenerator(model, max_batch=8, max_kv_tokens=span)
    for index, processed in enumerate(items):
        gen.insert(GenerationRequest(index, processed, max_tokens=4))
    gen.step()
    assert gen.stats()["running"] == 1 and gen.stats()["waiting"] == 1
    tokens, _ = run(gen)
    assert len(tokens[1]) == 4


def test_stop_token_and_cancel():
    model = tiny_model()
    items = prompts(model)
    first = single(model, items[0], 3)
    model.config.eos_token_id = first[1]
    gen = BatchGenerator(model, max_batch=4)
    gen.insert(GenerationRequest("a", items[0], max_tokens=10))
    gen.insert(GenerationRequest("b", items[1], max_tokens=10))
    started = [e.token for e in gen.step() if e.uid == "a" and e.token is not None]
    gen.cancel("b")
    tokens, reasons = run(gen)
    assert reasons == {"a": "stop"} and "b" not in tokens
    assert started + tokens.get("a", []) == first[: first.index(first[1])]
    assert not gen.rows and gen.cache is None


def test_seeded_sampling_does_not_depend_on_the_batch():
    model = tiny_model()
    items = prompts(model)

    def sampled(batch):
        gen = BatchGenerator(model, max_batch=8)
        for index in batch:
            gen.insert(
                GenerationRequest(
                    index, items[index], max_tokens=5, temperature=1.0, top_k=20, seed=11
                )
            )
        return run(gen)[0]

    alone = sampled([0])
    together = sampled([0, 1, 2])
    assert alone[0] == together[0]
