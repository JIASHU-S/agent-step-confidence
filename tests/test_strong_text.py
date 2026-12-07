import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("strong_text", ROOT / "scripts" / "25_strong_text_baseline.py")
strong = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strong)

QUESTIONS = {"q": "Was Alpha River longer than Beta Lake?"}
TITLES = {"q": ["Alpha River", "Beta Lake", "Gamma Hill"]}


def _steps():
    return [
        {"qid": "q", "t": 1, "kind": "Search", "arg": "Alpha River", "title": "Alpha River", "correct": 1,
         "obs": "[Alpha River] A waterway with a famous stone bridge."},
        {"qid": "q", "t": 2, "kind": "Search", "arg": "stone bridge", "title": "Alpha River", "correct": 0,
         "obs": "[Alpha River] A waterway with a famous stone bridge."},
        {"qid": "q", "t": 3, "kind": "Finish", "arg": "Alpha River", "correct": 1, "obs": "Episode finished."}]


def _row(F, t):
    return dict(zip(strong.EXTRA, F[t - 1]))


def test_features_detect_titles_and_reworded_repeats():
    F = strong.extra_features(_steps(), QUESTIONS, TITLES)
    first, second, finish = (_row(F, t) for t in (1, 2, 3))
    assert first["exact_title"] == 1 and first["best_title_in_q"] == 1 and first["best_title_seen"] == 0
    assert first["n_titles_seen"] == 0 and first["n_unseen_titles_in_q"] == 2
    # no word in common with the first query or any title, but it points back to the paragraph already read
    assert second["title_match"] == 0 and second["best_match_already_read"] == 1
    assert second["n_unseen_titles_in_q"] == 1
    assert finish["is_search"] == 0 and finish["max_obs_overlap"] == 1


def test_features_ignore_the_current_outcome_and_the_future():
    base = strong.extra_features(_steps(), QUESTIONS, TITLES)
    for t in (1, 2, 3):
        changed = _steps()
        for s in changed[t - 1:]:
            s.update(title="Gamma Hill", obs="[Gamma Hill] something else", correct=1 - s["correct"])
        for s in changed[t:]:
            s.update(arg="Gamma Hill")
        F = strong.extra_features(changed, QUESTIONS, TITLES)
        assert np.array_equal(F[:t], base[:t])
