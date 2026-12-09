"""Fine-tuned DeBERTa candidate of the text baseline (protocols/open_retrieval_v1.md, section 5).

It is a candidate like the ones in openmethods: the same steps, labels, folds and choice by out-of-fold AUROC, with the
number of epochs in the place of the regularisation strength. It sees the question, the earlier steps with what they
returned, and the current step. The question, the steps' own text and the current step are kept; the returned
paragraphs are shortened to fit, each to at most the same length.

Every fit is stored under a hash of its inputs, labels and settings, so an interrupted analysis resumes and a fit is
never reused for other data.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import save_npz

DEBERTA = "microsoft/deberta-v3-base@8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
SETTINGS = {"max_length": 512, "max_question": 120, "max_current": 180, "batch_size": 16, "micro_batch": 4, "lr": 2e-5,
            "weight_decay": 0.01, "warmup_epochs": 0.5, "max_grad_norm": 1.0, "epochs": 8, "seed": 0}


def past_steps(steps):
    """Per step: the (text, observation) pairs of the earlier steps of the same question."""
    by_q, out = defaultdict(list), [None] * len(steps)
    for i in sorted(range(len(steps)), key=lambda i: steps[i]["t"]):
        s = steps[i]
        out[i] = list(by_q[s["qid"]])
        by_q[s["qid"]].append((s.get("text") or "", s.get("obs") or ""))
    return out


def shorten(lengths, budget):
    """Largest common limit per paragraph such that the shortened lengths fit the budget."""
    lo, hi = 0, max(lengths, default=0)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in lengths) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def layout(question, past, current, cls, sep, limits):
    """Token IDs of one step. All arguments but `limits` are token ID lists; `past` is a list of (text, obs) pairs.
    When even the earlier steps' own texts do not fit, the oldest steps are dropped."""
    question, current = question[:limits["max_question"]], current[-limits["max_current"]:]
    room = limits["max_length"] - len(question) - len(current) - 4
    while past and sum(len(t) for t, _ in past) > room:
        past = past[1:]
    cap = shorten([len(o) for _, o in past], room - sum(len(t) for t, _ in past))
    history = [x for t, o in past for x in (*t, *o[:cap])]
    return [cls, *question, sep, *history, sep, *current, sep]


class Deberta:
    """Token IDs are built once per dataset; `trainer(ids_a, y, ids_b, settings)` returns [epochs, n_b] probabilities of
    a correct step. Tests pass their own trainer and IDs."""

    def __init__(self, ids, cache, spec=DEBERTA, settings=None, trainer=None):
        self.ids, self.cache, self.spec = ids, Path(cache), spec
        self.settings = {**SETTINGS, **(settings or {})}
        self.grid = tuple(range(1, self.settings["epochs"] + 1))
        self.trainer = trainer or (lambda a, y, b, s: finetune(spec, a, y, b, s))

    def prepare(self, a, b):
        return np.asarray(a), np.asarray(b)

    def scores(self, a, y, b):
        ids_a, ids_b = [self.ids[i] for i in a], [self.ids[i] for i in b]
        key = hashlib.sha256(json.dumps([self.spec, self.settings, ids_a, [int(v) for v in y], ids_b]).encode()).hexdigest()
        path = self.cache / f"{key[:32]}.npz"
        if not path.exists():
            p = np.asarray(self.trainer(ids_a, np.asarray(y, int), ids_b, self.settings), np.float32)
            if p.shape != (len(self.grid), len(b)) or not np.isfinite(p).all():
                raise ValueError(f"unexpected scores from the text model: shape {p.shape}")
            save_npz(path, p=p)
        with np.load(path) as z:
            return z["p"].astype(float)

    def predict(self, state, y, C, k):
        a, b = state
        if set(y) - {0, 1}:
            raise ValueError("the fine-tuned text model has two classes")
        out = np.zeros((len(b), k))
        if len(set(y)) < 2:
            out[:, y[0]] = 1.0
        else:
            p = self.scores(a, 1 - np.asarray(y), b)[self.grid.index(C)]  # class 0 is "correct"
            out[:, 0], out[:, 1] = p, 1 - p
        return out


def step_ids(steps, questions, spec=DEBERTA, settings=None):
    from transformers import AutoTokenizer

    name, revision = spec.split("@")
    tok, limits = AutoTokenizer.from_pretrained(name, revision=revision), {**SETTINGS, **(settings or {})}
    memo = {}

    def ids(text):
        if text not in memo:
            memo[text] = tok(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        return memo[text]

    return [layout(ids(questions[s["qid"]]), [(ids(t), ids(o)) for t, o in past], ids(s.get("text") or ""),
                   tok.cls_token_id, tok.sep_token_id, limits) for s, past in zip(steps, past_steps(steps))]


def finetune(spec, ids_a, y, ids_b, s):
    """Train on (ids_a, y) and return the probabilities of y = 1 on ids_b after every epoch. Constant learning rate
    after the warm-up, so the state after e epochs does not depend on the total number of epochs."""
    import torch
    from transformers import AutoModelForSequenceClassification, set_seed

    name, revision = spec.split("@")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(s["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, num_labels=2,
                                                              dtype=torch.float32).to(device)
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": s["weight_decay"]}, {"params": rest, "weight_decay": 0.0}],
                            lr=s["lr"])
    rng, y = np.random.default_rng(s["seed"]), torch.as_tensor(np.asarray(y), dtype=torch.long)
    size, n = s["batch_size"], len(ids_a)
    warmup = max(1, round(s["warmup_epochs"] * int(np.ceil(n / size))))
    pad = model.config.pad_token_id or 0

    def forward(rows):
        width = max(len(r) for r in rows)
        x = torch.full((len(rows), width), pad)
        for i, r in enumerate(rows):
            x[i, :len(r)] = torch.as_tensor(r)
        mask = (torch.arange(width)[None] < torch.as_tensor([len(r) for r in rows])[:, None]).long()
        with torch.autocast(device, dtype=torch.bfloat16):
            out = model(input_ids=x.to(device), attention_mask=mask.to(device)).logits
        return out.float()

    out, step = [], 0
    by_length = np.argsort([len(r) for r in ids_b], kind="stable")
    for _ in range(s["epochs"]):
        model.train()
        order = rng.permutation(n)
        for a in range(0, n, size):
            rows = order[a:a + size]
            step += 1
            for g in opt.param_groups:
                g["lr"] = s["lr"] * min(1.0, step / warmup)
            rows = rows[np.argsort([len(ids_a[i]) for i in rows], kind="stable")]
            for b in range(0, len(rows), s["micro_batch"]):  # gradients are summed, so memory is the only difference
                part = rows[b:b + s["micro_batch"]]
                loss = torch.nn.functional.cross_entropy(forward([ids_a[i] for i in part]), y[part].to(device), reduction="sum")
                (loss / len(rows)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), s["max_grad_norm"])
            opt.step()
            opt.zero_grad(set_to_none=True)
        model.eval()
        p = np.zeros(len(ids_b), np.float32)
        with torch.no_grad():
            for a in range(0, len(ids_b), size):
                rows = by_length[a:a + size]
                p[rows] = torch.softmax(forward([ids_b[i] for i in rows]), -1)[:, 1].cpu().numpy()
        out.append(p)
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.stack(out)
