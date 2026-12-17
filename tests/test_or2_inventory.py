"""A blocked MuSiQue component can be connected through a filtered-out question."""
from pathlib import Path
import runpy

inventory = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/38_or2_inventory.py"))["inventory"]


def test_component_exclusion_and_reserves():
    def item(q, question, hops=(), gold=(1,)):
        return dict(id=q, question=question, hops=hops, gold=gold)
    records = {
        "musique_dev": [item("old", "previous test", ["a"]), item("link", "bridge", ["a", "b"], None),
                        item("blocked", "cannot use", ["b"]), item("ok", "blue river", ["c"])],
        "musique_train": [item("train", "hidden history")],
        "hotpot": [item("old", "previous target"), item("new", "copper kettle")],
        "2wiki": [item("reserve", "unused reserve"), item("new", "lunar authors"),
                  item("same", "Copper Kettle!"), item("trivia", "rainfall patterns")],
    }
    mf = dict(rule={"near_dup_cosine": 0.8}, splits={
        "musique": {"test": ["old"], "train": ["train"]}, "hotpot": {"train": ["old"]},
        "2wiki_source": {"reserve": ["reserve"]}})
    result = inventory(records, {}, {"trivia": ["rainfall patterns"]}, mf)
    assert result["musique"]["available_components"] == 1
    assert result["datasets"]["musique"]["before_similarity"] == 1
    assert result["datasets"]["2wiki"]["excluded"]["same_text"] == 2
    assert all(d["available"] == 1 for d in result["datasets"].values())
