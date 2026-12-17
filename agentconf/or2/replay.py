"""Token-preserving OR2 replay for the pinned byte-level tokenizers."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .candidates import Candidate, parse_draw, step_prefix


def encode(tok, text):
    return tuple(tok.encode(text, add_special_tokens=False))


def decode(tok, ids):
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


@lru_cache(maxsize=1)
def _byte_map():
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    return {v: k for k, v in bytes_to_unicode().items()}


def _pieces(tok, ids):
    """Byte offsets also work for a single Unicode character split across tokens."""
    byte_map, special = _byte_map(), set(tok.all_special_ids)
    return [p.encode() if i in special else bytes(byte_map[c] for c in p)
            for i, p in zip(ids, tok.convert_ids_to_tokens(list(ids)))]


def _offsets(tok, ids):
    pieces = _pieces(tok, ids)
    if b"".join(pieces).decode(errors="replace") != decode(tok, ids):
        raise ValueError("tokenizer does not use the expected byte-level decoding")
    return np.cumsum([0, *map(len, pieces)])


@dataclass(frozen=True)
class Prefix:
    design: str
    ids: tuple[int, ...]
    step: str
    converted: bool


def prepare_prefix(tok, state, design, prompt_ids, greedy_ids):
    """prompt_ids are the actual generation input through 'Thought t:'.
    greedy_ids are the generated tokens only. Never include the greedy argument.
    """
    prompt, suffix = decode(tok, prompt_ids), decode(tok, greedy_ids)
    if not prompt.endswith(state.marker):
        raise ValueError("missing current thought marker")
    step = step_prefix(state, design, state.marker + suffix)
    tail = step[len(state.marker):]
    offsets = _offsets(tok, greedy_ids)
    n = len(tail.encode())
    cut = int(offsets.searchsorted(n))
    converted = offsets[cut] != n
    ids = encode(tok, prompt + tail) if converted else tuple(prompt_ids) + tuple(greedy_ids[:cut])
    if decode(tok, ids) != prompt + tail:
        raise ValueError("prefix boundary mismatch")
    return Prefix(design, ids, step, bool(converted))


@dataclass(frozen=True)
class Draw:
    prefix: Prefix
    continuation: tuple[int, ...]
    candidate: Candidate
    action: tuple[int, ...] = ()
    argument: tuple[int, ...] = ()

    @property
    def ids(self):
        return self.prefix.ids + self.continuation


def align(tok, prefix, generated_ids, eos_ids=(), *, reference=False):
    """generated_ids includes the input. Pool whole tokens intersecting a span.

    A token crossing ']' is included once, even when it also contains trailing
    bytes. The displayed action ends at ']'. A later token never enters H or L.
    """
    ids = tuple(map(int, generated_ids))
    k = len(prefix.ids)
    if ids[:k] != prefix.ids:
        raise ValueError("generation changed the shared prefix")
    new = ids[k:]
    if len(new) > 128:
        raise ValueError("continuation exceeds the protocol budget")
    end = next((j for j, i in enumerate(new) if i in eos_ids), len(new))
    raw = decode(tok, new[:end])
    c = parse_draw(prefix.design, prefix.step, raw, "eos" if end < len(new) else "limit", reference=reference)
    if not c.valid:
        return Draw(prefix, new, c)
    offsets = _offsets(tok, ids[:k + end])
    start = offsets[k] - len(prefix.step.encode())
    if start < 0 or not decode(tok, prefix.ids).endswith(prefix.step):
        raise ValueError("wrong prefix for this step")
    # Map displayed character spans back to bytes of the ORIGINAL tokens. Invalid
    # UTF-8 replaces one or more bytes with U+FFFD and cannot be re-encoded safely.
    raw_bytes = b"".join(_pieces(tok, new[:end]))
    if raw.encode() != raw_bytes:
        import codecs
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        boundaries = [0]
        for j, b in enumerate(raw_bytes):
            chars = decoder.decode(bytes([b]), final=j == len(raw_bytes) - 1)
            if chars:
                stop = j + 1 - len(decoder.getstate()[0])
                if len(chars) == 2:
                    boundaries.append(stop - 1)
                boundaries.append(stop)
        if len(boundaries) != len(raw) + 1:
            raise ValueError("cannot align decoded continuation")
    else:
        boundaries = None

    def byte_pos(pos):
        if boundaries is not None and pos >= len(prefix.step):
            return offsets[k] + boundaries[pos - len(prefix.step)]
        return start + len(c.text[:pos].encode())

    def span(chars):
        a, b = map(byte_pos, chars)
        return tuple(np.flatnonzero((offsets[1:] > a) & (offsets[:-1] < b)).tolist())

    action, argument = span(c.action), span(c.argument) if c.arg else ()
    if (not action or action[0] == 0 or (c.arg and not argument)
            or (argument and argument[0] < k) or not set(argument) <= set(action)):
        raise ValueError("invalid action or argument token span")
    return Draw(prefix, new, c, action, argument)


def replay(model, draws, layers, pad_id):
    """Right-pad a batch with explicit masking. No re-tokenization or previous candidate cache."""
    import torch

    if model.training or not draws or any(not d.candidate.valid for d in draws):
        raise ValueError("expected an eval model and valid draws")
    lengths = [d.action[-1] + 1 for d in draws]
    ids = torch.full((len(draws), max(lengths)), pad_id, dtype=torch.long, device=model.device)
    for i, (d, n) in enumerate(zip(draws, lengths)):
        ids[i, :n] = torch.tensor(d.ids[:n], device=ids.device)
    mask = torch.arange(ids.shape[1], device=ids.device)[None, :] < torch.tensor(lengths, device=ids.device)[:, None]
    results = []
    with torch.inference_mode():
        positions = sorted({j - 1 for d in draws for j in d.action})
        col = {p: k for k, p in enumerate(positions)}
        out = model(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True,
                    use_cache=False, logits_to_keep=torch.tensor(positions, device=ids.device))
        for i, d in enumerate(draws):
            idx = list(d.action)
            states = torch.stack([out.hidden_states[l][i, idx].to(ids.device) for l in layers]).float()
            # Predict token j from the preceding position j-1, before any sampling transform.
            logits = out.logits[i, [col[j - 1] for j in idx]].float()
            logp = torch.log_softmax(logits, dim=-1).gather(1, ids[i, idx, None].to(logits.device))
            full = logp[:, 0].cpu().numpy()
            arg = full[[d.action.index(j) for j in d.argument]]
            results.append(dict(mean=states.mean(1).cpu().numpy(), last=states[:, -1].cpu().numpy(),
                                lp_mean=float(arg.mean()) if len(arg) else 0.,
                                lp_min=float(arg.min()) if len(arg) else 0., n_tokens=len(arg),
                                action_lp_mean=float(full.mean()), action_lp_min=float(full.min()),
                                action_n_tokens=len(full)))
    return results


def replay_independent(model, draws, layers, pad_id):
    """Canonical collection path. The shape of a sibling never changes this forward pass."""
    return [replay(model, [d], layers, pad_id)[0] for d in draws]


def sample_six(model, tok, name, state, prefix, temperature, base=0):
    """Independent streams for the six attempts. Retain invalid and duplicate draws."""
    import torch
    from transformers import StoppingCriteriaList
    from ..env import parse_action

    if model.training or temperature not in (0.7, 1.0):
        raise ValueError("expected eval mode and a development temperature")
    prompt = torch.tensor([prefix.ids], device=model.device)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos

    def stop(input_ids, scores, **kwargs):
        raw = decode(tok, input_ids[0, prompt.shape[1]:].tolist())
        if prefix.design == "A1":
            return any(ch in raw for ch in "]\r\n")
        return parse_action(prefix.step + raw)[2] is not None or "\nObservation" in raw or "Observation " in raw

    draws = []
    with torch.random.fork_rng(), torch.inference_mode():
        for j in range(6):
            torch.manual_seed(state.seed(name, prefix.design, j, base))
            seq = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                 do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                                 repetition_penalty=1.0, max_new_tokens=128, pad_token_id=tok.pad_token_id,
                                 stopping_criteria=StoppingCriteriaList([stop]))
            draws.append(align(tok, prefix, seq[0].tolist(), eos))
    return draws
