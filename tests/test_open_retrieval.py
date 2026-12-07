"""Open-pool environment, paragraph IDs, action classes and question selection (protocols/open_retrieval_v1.md)."""
import pytest

from agentconf.opendata import Selector, from_hotpot, from_musique, gold_ids, hop_groups
from agentconf.openpool import OpenEnv, Pool, action_class

A = ("Penguin", "Penguins are flightless sea birds that live almost only in the Southern Hemisphere")
A2 = ("Penguin", "Penguins are flightless sea birds that live almost exclusively in the Southern Hemisphere today")
B = ("Penguin", "The publisher was founded in London by Allen Lane during 1935 as a paperback line")
C = ("Emperor", "The emperor is the tallest of all living species and breeds on Antarctic ice")
D = ("Żubr", "A bison found in Polish forests")


@pytest.fixture
def pool():
    return Pool([A, A2, B, C, D])


def hit(pool, q):
    i = pool.search(q)
    return None if i is None else pool.ids[i]


def test_versions_share_an_id_and_the_longest_is_returned(pool):
    assert len(pool) == 4 and pool.n_versions == 5
    assert pool.id_of(*A) == pool.id_of(*A2) != pool.id_of(*B)
    assert pool.texts[pool.ids.index(pool.id_of(*A))] == A2[1]
    with pytest.raises(KeyError):
        pool.id_of("Penguin", "not in the pool")


def test_pool_does_not_depend_on_input_order(pool):
    other = Pool([D, C, B, A2, A, A])
    assert other.ids == pool.ids and other.texts == pool.texts
    for q in ("Penguin", "penguin publisher London", "tallest species", "sea birds"):
        assert hit(other, q) == hit(pool, q)


def test_search_rules(pool):
    assert hit(pool, "emperor") == pool.id_of(*C)
    assert hit(pool, "zubr") == pool.id_of(*D)  # diacritics are ignored, also for letters without a decomposition
    assert hit(pool, "Allen Lane publisher") == pool.id_of(*B)
    assert hit(pool, "Penguin") in {pool.id_of(*A), pool.id_of(*B)}
    assert pool.search("the") is None and pool.search("") is None and pool.search("xylophone") is None


def test_equal_scores_resolve_to_the_smallest_id():
    p = Pool([("One", "shared words here"), ("Two", "shared words here")])
    assert p.search("shared words") == 0


def test_read_paragraphs_are_skipped_and_the_next_best_is_returned(pool):
    env = OpenEnv(pool, [pool.id_of(*A)], ["x"])
    steps = [env.step("Search", q)[1] for q in ("Allen Lane publisher London", "Penguin", "Penguin")]
    # the same title is searched twice: B was read, so the supporting paragraph A comes next, then another page or none
    assert [s["etype"] for s in steps[:2]] == ["search_distractor", "search_ok"]
    assert steps[0]["title"] == steps[1]["title"] and steps[0]["pid"] != steps[1]["pid"]
    assert steps[2]["requery"] and steps[2]["pid"] not in (steps[0]["pid"], steps[1]["pid"])
    assert steps[2]["etype"] in ("search_distractor", "search_nomatch") and not steps[0]["requery"]
    for _ in range(4):
        s = env.step("Search", "Penguin")[1]
    assert s["etype"] == "search_nomatch" and s["requery"]  # nothing with a matching word is left
    assert OpenEnv(pool, [], ["x"]).step("Search", "Penguin")[1]["pid"] in {pool.id_of(*A), pool.id_of(*B)}  # per episode


def test_a_version_of_the_supporting_paragraph_counts_as_support():
    p = Pool([A, A2, C])
    env = OpenEnv(p, [p.id_of(*A)], ["x"])  # the question's own context has the shorter version
    assert env.step("Search", "Penguin")[1]["etype"] == "search_ok"
    again = env.step("Search", "exclusively Southern Hemisphere today")[1]
    assert again["requery"] and again["pid"] != p.id_of(*A)  # both versions count as read


def test_without_skipping_a_read_paragraph_is_a_repeat(pool):
    env = OpenEnv(pool, [pool.id_of(*A)], ["x"], skip_read=False)
    kinds = [env.step("Search", q)[1] for q in ("flightless sea birds", "Allen Lane publisher London",
                                                "paperback line founded 1935", "birds Southern Hemisphere")]
    assert [k["etype"] for k in kinds] == ["search_ok", "search_distractor", "search_repeat", "search_repeat"]
    assert [k["correct"] for k in kinds] == [1, 0, 0, 0] and not any(k["requery"] for k in kinds)


def test_finish_uses_the_best_alias_and_other_outcomes(pool):
    env = OpenEnv(pool, [], ["United States of America", "USA"], max_obs_words=3)
    assert env.step("Search", "xylophone")[1]["etype"] == "search_nomatch"
    assert env.step("invalid", "")[1]["etype"] == "invalid" and not env.done
    assert env.step("Search", "emperor")[0] == "[Emperor] The emperor is ..."
    _, lab = env.step("Finish", "USA")
    assert lab["correct"] == 1 and lab["f1"] == 1 and env.done


def test_action_classes(pool, monkeypatch):
    q1, q2 = "flightless sea birds", "birds Southern Hemisphere"
    assert action_class("Search", q1, pool) == action_class("Search", q2, pool)
    assert action_class("Search", "xylophone", pool) == action_class("Search", "kazoo", pool) == "Search:<none>"
    # with paragraphs read, the class is the paragraph this step would return
    read = {pool.id_of(*C)}
    env = OpenEnv(pool, [], ["x"])
    env.read |= read
    assert action_class("Search", "Emperor", pool, read) != action_class("Search", "Emperor", pool)
    pid = env.step("Search", "emperor species")[1]["pid"]
    assert action_class("Search", "emperor species", pool, read) == (f"Search:id:{pid}" if pid else "Search:<none>")
    calls = []
    monkeypatch.setattr(Pool, "search", lambda self, q, skip=(): calls.append(q))
    assert action_class("Search", q1) != action_class("Search", q2)
    assert action_class("Search", "The  Emperor!") == action_class("Search", "emperor")
    assert action_class("Finish", "the USA", pool) == action_class("Finish", "usa") != action_class("Search", "usa")
    assert action_class("Search", "", pool) == "Search:<empty>" != action_class("Finish", " ", pool)
    assert action_class("invalid", "a") == action_class("invalid", "b")
    assert not calls


# ---------------------------------------------------------------- records

def test_hotpot_support_mapping():
    e = {"id": "1", "question": "q", "answer": "a", "type": "", "titles": ["T", "U"], "sentences": [["x. ", "y."], ["z"]],
         "supporting_titles": ["T", "U"], "supporting_ordered": ["U", "T"]}
    r = from_hotpot(e)
    assert r["paragraphs"] == [("T", "x. y."), ("U", "z")] and r["gold"] == [1, 0]
    assert gold_ids(r, p := Pool(r["paragraphs"])) == [p.id_of("U", "z"), p.id_of("T", "x. y.")]
    assert from_hotpot({**e, "supporting_ordered": ["U", "missing"]})["gold"] is None
    two = {**e, "titles": ["T", "T"], "supporting_ordered": ["T"]}
    assert from_hotpot(two)["gold"] is None  # one title, two texts: the annotation is ambiguous


def test_musique_record_and_groups():
    e = {"id": "2hop__1_2", "question": "q", "answer": "a", "answer_aliases": ["b"],
         "paragraphs": [{"title": "T", "paragraph_text": "x"}, {"title": "T", "paragraph_text": "y"}],
         "question_decomposition": [{"id": 1, "paragraph_support_idx": 1}, {"id": 2, "paragraph_support_idx": 0}]}
    r = from_musique(e)
    assert r["answers"] == ["a", "b"] and r["gold"] == [1, 0] and r["hops"] == ["1", "2"] and r["type"] == "2hop"
    rs = [{"id": i, "hops": h} for i, h in (("a", ["1", "2"]), ("b", ["2", "3"]), ("c", ["3"]), ("d", ["9"]), ("e", []))]
    assert hop_groups(rs) == {"a": "a", "b": "a", "c": "a", "d": "d", "e": "e"}


# ---------------------------------------------------------------- selection

WORDS = ("river bridge castle painter engine violin harbor comet glacier senator novel orchid copper temple falcon "
         "lantern meadow voyage cinema marble").split()


def questions(prefix, n):
    return [(f"{prefix}{i}", f"{WORDS[i % 20]} {WORDS[(i * 7 + 3) % 20]} {prefix}{i}x {prefix}{i}y {prefix}{i}z")
            for i in range(n)]


def test_selection_has_no_conflicts_and_is_deterministic():
    a, b = questions("a", 40), questions("b", 40)
    long = "which famous painter from the northern harbor built the old copper temple near the glacier"
    a += [("dupA", long)]
    b += [("dupB", long + " today"), ("refB", "who wrote the novel about a violin")]
    refs = {"old": ["Who wrote the novel about a violin?"]}

    def run(x, y, chunk):
        s = Selector({"A": x, "B": y}, refs)
        p = {"A/test": ("A", s.take("A", [i for i, _ in x], 41, chunk)[0])}
        ids, rep = s.take("B", [i for i, _ in y], 100, chunk)
        p["B/test"] = ("B", ids)
        return s, p, rep

    s, p, rep = run(a, b, 500)
    assert "dupA" in p["A/test"][1] and len(p["A/test"][1]) == 41
    assert set(p["B/test"][1]) == {i for i, _ in questions("b", 40)}  # dupB lost to dupA, refB to the reference
    assert rep == {"same_text": 1, "near_duplicate": 1}
    assert not any(v for c in s.conflicts(p).values() for v in c.values())
    assert run(a[::-1], b[::-1], 7)[1] == p


def test_successive_calls_are_disjoint_and_conflicts_are_detected():
    q = questions("a", 30) + [("x1", "alpha beta gamma delta epsilon zeta"), ("x2", "alpha beta gamma delta epsilon zeta eta")]
    s = Selector({"A": q}, {})
    ids = [i for i, _ in q]
    one, two = s.take("A", ids, 10)[0], s.take("A", ids, 10)[0]
    assert len(one) == len(two) == 10 and not set(one) & set(two)
    c = s.conflicts({"p": ("A", ["x1", "a0"]), "q": ("A", ["x2", "a0"])})
    assert c["p | q"] == {"ids": 1, "same_text": 1, "near": 2}
    assert c["p | p"] == {"ids": 0, "same_text": 0, "near": 0}
