"""Open-retrieval ReAct episodes and matched-source items (protocols/open_retrieval_v1.md, sections 4-6).

Per step: label and paragraph ID, hidden states over the action span, token log-probs, k sampled alternatives (raw
text is kept), P(True), verbal confidence, and the cost of each. Every signal is computed before the action is
executed. Sampling consistency and entropy are stored in two versions: `hit` groups searches by the paragraph they
would return, which looks up the index; `text` groups them by the normalised query and never does.
"""
import re
import time
from collections import Counter

import numpy as np

from .agent import STOP, _cut_step, _parse_score
from .model import generate, span_features
from .openpool import OpenEnv, Pool, action_class
from .openprompts import agent_messages, ptrue_messages, render, source_context, source_messages, verbal_messages
from .prompts import qa_messages
from .sources import clean_title_answer
from .text import f1, matches_alias


def agreement(main, others):
    """Share of sampled actions in the main action's class, and the entropy of the sampled classes (nats)."""
    if not others:
        return float("nan"), float("nan")
    p = np.array(list(Counter(others).values()), float) / len(others)
    return float(np.mean([o == main for o in others])), float(-(p * np.log(p)).sum() + 0.0)


def sampling_signals(kind, arg, samples, pool, read=()):
    """samples: [{"text", "kind", "arg"}] in sampling order. k = all samples, and the first 5 separately.
    read: IDs of the paragraphs returned in earlier steps."""
    out = {}
    for name, p in (("hit", pool), ("text", None)):
        main = action_class(kind, arg, p, read)
        others = [action_class(s["kind"], s["arg"], p, read) for s in samples]
        out[f"consistency_{name}"], out[f"entropy_{name}"] = agreement(main, others)
        out[f"consistency_{name}_5"], out[f"entropy_{name}_5"] = agreement(main, others[:5])
    return out


def true_false_ids(tok):
    """First-token IDs of the spellings of True and False, without tokens that could start either."""
    ids = [{tok(v, add_special_tokens=False)["input_ids"][0] for v in (w, " " + w, w.lower(), w.upper())}
           for w in ("True", "False")]
    both = ids[0] & ids[1]
    ids = [sorted(x - both) for x in ids]
    if not all(ids):
        raise ValueError("the tokenizer does not separate True from False at the first token")
    return ids


def p_true(model, tok, prompt, ids=None):
    """P(True) / (P(True) + P(False)) at the next token, and the probability mass on either word."""
    import torch

    yes, no = ids or true_false_ids(tok)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False).to(model.device)
    with torch.no_grad():
        logits = model(**enc, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    p = torch.softmax(logits, -1)
    a, b = float(p[yes].sum()), float(p[no].sum())
    return (a / (a + b) if a + b > 0 else float("nan")), a + b


class Clock:
    def __init__(self):
        self.seconds, self.last = {}, time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self.last
        self.last = now


def run_open_episode(model, tok, record, pool, gold, layers, max_steps=8, k_samples=10, temperature=0.7,
                     max_new_tokens=128, progress=None):
    """record: agentconf.opendata record; gold: its supporting paragraph IDs. Returns episode, steps, mean, last."""
    env = OpenEnv(pool, gold, record["answers"])
    question = record["question"]
    prompt = render(tok, agent_messages(question))
    tf_ids = true_false_ids(tok)

    def n_tok(texts):
        return sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)

    traj, steps, means, lasts = "", [], [], []
    for t in range(1, max_steps + 1):
        clock = Clock()
        prefix = prompt + traj + f"Thought {t}:"
        raw = generate(model, tok, prefix, max_new_tokens=max_new_tokens, stop_strings=STOP)[0]
        step_text, kind, arg = _cut_step(f"Thought {t}:" + raw)
        clock.lap("action")

        m = re.search(r"Action\s*\d*\s*:", step_text)
        a0 = m.start() if (m and kind != "invalid") else 0
        base = len(prompt + traj)
        f = span_features(model, tok, prompt + traj + step_text, (base + a0, base + len(step_text)), layers)
        clock.lap("features")

        raws = generate(model, tok, prefix, n=k_samples, do_sample=True, temperature=temperature,
                        max_new_tokens=max_new_tokens, stop_strings=STOP, sample_batch_size=k_samples)
        samples = [dict(zip(("text", "kind", "arg"), _cut_step(f"Thought {t}:" + r))) for r in raws]
        clock.lap("sampling")
        signals = sampling_signals(kind, arg, samples, pool, frozenset(env.read))
        clock.lap("grouping")

        shown = traj + step_text + "\n"
        pt, mass = p_true(model, tok, render(tok, ptrue_messages(question, shown, t)), tf_ids)
        clock.lap("p_true")
        verbal_raw = generate(model, tok, render(tok, verbal_messages(question, shown, t)), max_new_tokens=24)[0]
        clock.lap("verbal")

        obs, label = env.step(kind, arg)  # the action is executed only after every signal is computed
        clock.lap("execute")
        steps.append({
            "qid": record["id"], "t": t, "kind": kind, "arg": arg, "text": step_text, "obs": obs, **label,
            "lp_mean": f["lp_mean"], "lp_min": f["lp_min"], "n_tokens": f["n_tokens"], **signals,
            "p_true": pt, "p_true_mass": mass, "verbalized": _parse_score(verbal_raw), "verbal_raw": verbal_raw,
            "samples": samples,
            "cost": {"seconds": {k: round(v, 4) for k, v in clock.seconds.items()},
                     "prompt_tokens": n_tok([prefix]), "action_tokens": n_tok([raw]), "sample_tokens": n_tok(raws),
                     "verbal_tokens": n_tok([verbal_raw]),
                     "hit_lookups": sum(x == "Search" and bool(a.strip())
                                        for x, a in [(kind, arg)] + [(s["kind"], s["arg"]) for s in samples])}})
        means.append(f["mean"])
        lasts.append(f["last"])
        traj = shown + f"Observation {t}: {obs}\n"
        if progress:
            progress(t, clock.seconds)
        if env.done:
            break
    gold_titles = sorted({pool.titles[pool.ids.index(g)] for g in gold}) if gold else []
    episode = {"qid": record["id"], "question": question, "gold": record["answers"][0], "type": record["type"],
               "gold_ids": list(gold), "gold_titles": gold_titles, "n_steps": len(steps), "finished": env.done,
               "answer": env.answer, "success": int(bool(env.done and steps[-1]["correct"])), "transcript": traj}
    return episode, steps, np.stack(means), np.stack(lasts)


# ---------------------------------------------------------------- source items

def _short_answer(model, tok, messages, layers, max_new_tokens):
    """Greedy one-line answer and the hidden states over exactly that answer."""
    prompt = render(tok, messages)
    raw = generate(model, tok, prompt, max_new_tokens=max_new_tokens)[0]
    ans = clean_title_answer(raw) or "unknown"
    return raw, ans, span_features(model, tok, prompt + ans, (len(prompt), len(prompt) + len(ans)), layers)


def matched_item(record, hop):
    """Context shared by M-ans and M-doc, and the environment that labels M-doc. The pool is the question's own
    paragraphs; for hop 2 the first supporting paragraph has been read."""
    pool = Pool(record["paragraphs"])
    gold = [pool.id_of(*record["paragraphs"][i]) for i in record["gold"]]
    env, read = OpenEnv(pool, gold, record["answers"], skip_read=False), []
    if hop == 2:
        i = pool.ids.index(gold[0])
        text = " ".join(pool.texts[i].split()[:env.max_obs_words])
        env.read.add(gold[0])
        read = [(pool.titles[i], text)]
    titles = list(dict.fromkeys(t for t, _ in record["paragraphs"]))
    return env, source_context(record["question"], titles, read), read


def run_matched_item(model, tok, record, hop, layers, max_new_tokens=32):
    """Both tasks on one question. Returns (row, features) with a leading task axis in the features: ans, doc."""
    env, context, read = matched_item(record, hop)
    row, feats = {"id": record["id"], "hop": hop, "question": record["question"], "gold": record["answers"][0]}, []
    for task in ("ans", "doc"):
        raw, ans, f = _short_answer(model, tok, source_messages(task, context, read), layers, max_new_tokens)
        if task == "ans":
            score = max(f1(ans, a) for a in record["answers"])
            lab = {"correct": int(score >= env.finish_f1), "f1": score}
        else:
            _, lab = env.step("Search", ans)
            lab = {k: lab[k] for k in ("correct", "etype", "pid", "title")}
        row[task] = {"raw": raw, "answer": ans, **lab, "lp_mean": f["lp_mean"], "n_tokens": f["n_tokens"]}
        feats.append(f)
    return row, {k: np.stack([f[k] for f in feats]) for k in ("mean", "last")}


def run_trivia_item(model, tok, item, layers, max_new_tokens=24):
    """Closed-book TriviaQA answer (S0). Features get a task axis of length one."""
    raw, ans, f = _short_answer(model, tok, qa_messages(item["question"]), layers, max_new_tokens)
    row = {"id": item["id"], "question": item["question"],
           "ans": {"raw": raw, "answer": ans, "correct": int(matches_alias(ans, item["answers"])),
                   "lp_mean": f["lp_mean"], "n_tokens": f["n_tokens"]}}
    return row, {k: f[k][None] for k in ("mean", "last")}
