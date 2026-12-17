"""Aggregate inventory only. No OR2 question list, trajectories or score files are produced.

Rebuild the OR1 TF-IDF universe and mark all of its assigned IDs as occupied.
Use only metadata for filtering. No retrieval, generation, or model outputs.
"""
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.openrun import QUESTIONS, load_manifest, text_sha256
from agentconf.or2.selection import inventory, load_inputs


def main():
    mf = load_manifest()
    records, used, refs = load_inputs(mf)
    output = inventory(records, used, refs, mf)
    output["questions_v1_sha256_lf"] = text_sha256(QUESTIONS)
    print(json.dumps(output, indent=2), flush=True)
    (ROOT / "results/or2_inventory.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
