"""C1 branch identity, execution and scoring (OR2 §6)."""
from dataclasses import dataclass

from ..env import parse_action
from ..openpool import OpenEnv
from ..text import f1, normalize
from .candidates import lookup


@dataclass(frozen=True)
class Settings:
    model: str
    tokenizer: str
    pool_revision: str
    device: str
    precision: str
    runtime: str
    decoding: str
    stopping: str
    batch_size: int
    padding: str
    batch_construction: str


@dataclass(frozen=True)
class Branch:
    settings: Settings
    tokens: tuple[int, ...]
    question: str
    transcript: str
    action: str
    observation: str
    read: frozenset[str]
    t: int
    remaining: int


def fork(state, draw, pool, settings, max_steps=8):
    if state.t > max_steps or not draw.candidate.valid:
        raise ValueError("ineligible branch")
    # No gold labels or answer aliases are inputs to continued generation.
    result = lookup(state, draw.candidate, pool, ())
    return Branch(settings, draw.ids[:draw.action[-1] + 1], state.question, state.transcript,
                  draw.candidate.text, result.observation, result.read, state.t, max_steps - state.t)


@dataclass(frozen=True)
class Trace:
    steps: tuple
    answer: str | None


def continue_branch(branch, pool, greedy, cache=None):
    """greedy(question, history, marker, settings) -> (raw continuation, generated token IDs).

    Cache raw trajectories only. Pass cache=None to repeat independently.
    """
    if cache is not None and branch in cache:
        return cache[branch]
    env = OpenEnv(pool, (), [""])
    env.read.update(branch.read)
    history = branch.transcript + f"{branch.action}\nObservation {branch.t}: {branch.observation}\n"
    steps = []
    for t in range(branch.t + 1, branch.t + 1 + branch.remaining):
        marker = f"Thought {t}:"
        raw, ids = greedy(branch.question, history, marker, branch.settings)
        text = marker + raw
        kind, arg, end = parse_action(text)
        if end is None:
            text = text.split("\nObservation")[0].split("Observation ")[0].rstrip()
        else:
            text = text[:end]
        obs, record = env.step(kind, arg)
        steps.append((t, tuple(ids), text, kind, arg, record["pid"]))
        if env.done:
            break
        history += f"{text}\nObservation {t}: {obs}\n"
    trace = Trace(tuple(steps), env.answer)
    if cache is not None:
        cache[branch] = trace
    return trace


def score(trace, aliases):
    pred = trace.answer
    if not pred or not normalize(pred):
        return 0., 0
    return (max(f1(pred, gold) for gold in aliases),
            int(any(normalize(pred) == normalize(gold) for gold in aliases)))


def run_c1(upper_delta, epsilon):
    if not 0 < epsilon <= 1 or not 0 <= upper_delta <= 1:
        raise ValueError("a valid upper endpoint and prespecified margin are required")
    return upper_delta >= epsilon
