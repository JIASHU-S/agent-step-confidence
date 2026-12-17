"""Immutable OR2 inputs. The only retrieval call is downstream of feature construction."""
from dataclasses import dataclass
import hashlib
import json
import re

from ..env import ACTION_RE, parse_action
from ..openmethods import text_table
from ..openpool import OpenEnv
from ..textbase import contexts


@dataclass(frozen=True)
class Past:
    t: int
    kind: str
    arg: str
    text: str
    obs: str
    title: str | None
    pid: str | None


@dataclass(frozen=True)
class State:
    dataset: str
    qid: str
    question: str
    t: int
    history: tuple[Past, ...]

    @classmethod
    def before(cls, dataset, qid, question, t, rows):
        # Copy only fields visible at decision time. Never copy a current or future outcome.
        past = tuple(Past(r["t"], r["kind"], r["arg"], r["text"], r["obs"], r.get("title"), r.get("pid"))
                     for r in rows if r["qid"] == qid and r.get("dataset", dataset) == dataset and r["t"] < t)
        if t < 1 or [p.t for p in past] != list(range(1, t)) or any(p.kind == "Finish" for p in past):
            raise ValueError("expected one complete chronological reference history")
        return cls(dataset, qid, question, t, past)

    @property
    def read(self):
        return frozenset(p.pid for p in self.history if p.pid is not None)

    @property
    def marker(self):
        return f"Thought {self.t}:"

    @property
    def transcript(self):
        return "".join(f"{p.text}\nObservation {p.t}: {p.obs}\n" for p in self.history)

    def seed(self, model, design, draw, base=0):
        if design not in ("A1", "A2") or draw not in range(6):
            raise ValueError("expected design A1/A2 and draw 0..5")
        key = [base, model, self.dataset, self.qid, self.t, design, draw]
        return int.from_bytes(hashlib.sha256(json.dumps(key).encode()).digest()[:8], "big")


@dataclass(frozen=True)
class Candidate:
    text: str
    arg: str
    reason: str | None
    # Character offsets relative to the current step, excluding argument padding.
    action: tuple[int, int] | None = None
    argument: tuple[int, int] | None = None

    @property
    def valid(self):
        return self.reason is None


def step_prefix(state, design, reference):
    """reference is the complete greedy step, including 'Thought t:'."""
    if not reference.startswith(state.marker):
        raise ValueError("reference has the wrong step marker")
    m = ACTION_RE.search(reference)
    if m is None or m[1].lower() != "search":
        raise ValueError("a reference Search is required")
    if design == "A1":
        return reference[:m.start(2)]
    if design == "A2":
        return state.marker
    raise ValueError(design)


def parse_draw(design, prefix, raw, stop="limit", *, reference=False):
    """Parse one decoded continuation, with any terminal EOS already removed."""
    if design == "A1":
        if not re.search(r"Search\s*\[$", prefix, re.I):
            raise ValueError("expected the A1 prefix to end at the opening bracket")
        first = re.search(r"[\]\r\n]", raw)
        if first is None or first[0] != "]":
            return Candidate(prefix + raw, "", "newline" if first else stop)
        raw = raw[:first.end()]
    elif design != "A2":
        raise ValueError(design)
    text = prefix + raw
    kind, arg, end = parse_action(text)
    if kind != "Search":
        return Candidate(text[:end], arg, "finish" if kind == "Finish" else "malformed")
    if not arg and not reference:
        return Candidate(text[:end], "", "empty")
    m = ACTION_RE.search(text)
    start = m.start(2) + len(m[2]) - len(m[2].lstrip())
    return Candidate(text[:end], arg, None, (m.start(), end), (start, start + len(arg)))


def visible_features(state, candidate):
    """Run OR1's chronological builders on one branch at a time, never on sibling rows."""
    if not candidate.valid:
        raise ValueError("invalid candidate")
    questions = {state.qid: state.question}
    path = [dict(qid=state.qid, t=p.t, kind=p.kind, arg=p.arg, text=p.text, obs=p.obs, title=p.title)
            for p in state.history]
    path.append(dict(qid=state.qid, t=state.t, text=candidate.text, kind="Search", arg=candidate.arg))
    return text_table(path, questions)[-1], contexts(path, questions)[-1]


@dataclass(frozen=True)
class Outcome:
    observation: str
    pid: str | None
    read: frozenset[str]
    hit: int


def lookup(state, candidate, pool, support):
    if not candidate.valid:
        raise ValueError("invalid candidate")
    env = OpenEnv(pool, support, [])
    env.read.update(state.read)
    obs, label = env.step("Search", candidate.arg)
    return Outcome(obs, label["pid"], frozenset(env.read), label["correct"])
