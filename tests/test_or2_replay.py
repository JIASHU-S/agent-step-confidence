import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from agentconf.or2.candidates import State
from agentconf.or2.replay import align, decode, encode, prepare_prefix, replay, sample_six


@pytest.fixture(scope="module")
def tiny():
    # A byte vocabulary without merges makes the hand-computed offsets explicit.
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(["ABC"], trainers.BpeTrainer(vocab_size=257, special_tokens=["<eos>"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<eos>")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                         max_position_embeddings=512, eos_token_id=tok.eos_token_id,
                                         pad_token_id=tok.pad_token_id)).eval()
    state = State.before("mock", "1", "?", 1, [])
    return model, tok, state


def test_hand_checked_spans_and_logprobs(tiny):
    model, tok, s = tiny
    prompt = encode(tok, "Header\nThought 1:")
    greedy = encode(tok, " Look.\nAction 1: Search[AB]")
    draws = []
    for design in ("A1", "A2"):
        p = prepare_prefix(tok, s, design, prompt, greedy)
        tail = "" if design == "A1" else " Look.\nAction 1: Search["
        for arg in ("AB", "河"):
            seq = p.ids + encode(tok, tail + arg + "]memo")
            d = align(tok, p, seq)
            assert d.action == tuple(range(len(prompt) + 7, len(seq) - 4))
            assert d.argument == tuple(range(len(seq) - 5 - len(arg.encode()), len(seq) - 5))
            assert decode(tok, [seq[i] for i in d.argument]) == arg
            draws.append(d)
        with pytest.raises(ValueError, match="prefix"):
            align(tok, p, (99,) + seq[1:])
    expected = replay(model, draws, [0, 1, 2], tok.pad_token_id)
    for d, f in zip(draws, expected):
        ids = torch.tensor([d.ids])
        with torch.no_grad():
            ref = model(ids, output_hidden_states=True)
        hs = torch.stack([h[0, list(d.action)] for h in ref.hidden_states])
        np.testing.assert_allclose(f["mean"], hs.mean(1).numpy(), atol=1e-5)
        np.testing.assert_allclose(f["last"], hs[:, -1].numpy(), atol=1e-5)
        lp = torch.log_softmax(ref.logits[0], -1)
        for name, span in (("", d.argument), ("action_", d.action)):
            values = [lp[j - 1, d.ids[j]].item() for j in span]
            assert f[name + "lp_mean"] == pytest.approx(np.mean(values), abs=1e-5)
            assert f[name + "lp_min"] == pytest.approx(min(values), abs=1e-5)
        single = replay(model, [d], [0, 1, 2], tok.pad_token_id)[0]
        for k in single:
            np.testing.assert_allclose(single[k], f[k], atol=1e-5)
    # Changing only the query changes its own action representation.
    assert not np.allclose(expected[0]["last"], expected[1]["last"])


def test_duplicate_invalid_and_rng(tiny, monkeypatch):
    model, tok, state = tiny
    p = prepare_prefix(tok, state, "A1", encode(tok, state.marker), encode(tok, " Action 1: Search[X]"))
    seeds = []
    tails = ["Q]", "Q]", "]", "No\n", "X", "X<eos>]"]

    def generate(**kw):
        seeds.append(torch.initial_seed())
        assert kw["do_sample"] and kw["top_p"] == kw["repetition_penalty"] == 1
        assert kw["top_k"] == 0 and kw["max_new_tokens"] == 128 and kw["temperature"] == 0.7
        seq = torch.tensor([p.ids + encode(tok, tails[len(seeds) - 1])])
        if len(seeds) <= 4:
            assert kw["stopping_criteria"](seq, None).item()
        return seq

    monkeypatch.setattr(model, "generate", generate)
    before = torch.random.get_rng_state()
    draws = sample_six(model, tok, "m", state, p, 0.7)
    assert torch.equal(before, torch.random.get_rng_state())
    assert seeds == [state.seed("m", "A1", j) for j in range(6)]
    assert [d.candidate.reason for d in draws] == [None, None, "empty", "newline", "limit", "eos"]
    assert draws[0].continuation == draws[1].continuation


def test_malformed_utf8_in_generated_bytes(tiny):
    _, tok, state = tiny
    p = prepare_prefix(tok, state, "A1", encode(tok, state.marker), encode(tok, " Action 1: Search[X]"))
    tail = encode(tok, "河")[:1] + encode(tok, "]")
    d = align(tok, p, p.ids + tail)
    assert d.candidate.arg == "\ufffd" and d.argument == (len(p.ids),)


def test_real_tiny_generation(tiny):
    model, tok, state = tiny
    p = prepare_prefix(tok, state, "A1", encode(tok, state.marker), encode(tok, " Action 1: Search[X]"))
    first = sample_six(model, tok, "tiny", state, p, 1.)
    assert len(first) == 6 and all(0 < len(d.continuation) <= 128 for d in first)
    assert first == sample_six(model, tok, "tiny", state, p, 1.)
    for d in first:
        assert d.ids[:len(p.ids)] == p.ids
        assert d.candidate.valid or d.candidate.reason in {"eos", "newline", "empty", "limit"}
