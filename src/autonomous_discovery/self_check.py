"""Can measured behavior help Gemma implement its own proposed changes?

Reuse the 72 fixed decisions in diagnosis. Declare intent before showing
candidate formulas. Pair one revision with and without execution evidence.
"""

import argparse
import json
from itertools import product
from pathlib import Path

from autonomous_discovery import cross_domain as trial
from autonomous_discovery import diagnosis, representation as rep
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import recorder

INTENTS = ["".join(chars) for chars in product("IDN?", repeat=4)]
KEY = """Describe how priority should respond when one variable increases
while the others stay fixed. Use four characters in order u,w,g,a.
I = should increase, D = should decrease, N = should have no effect,
? = unspecified or mixed. Flat stretches are allowed for I and D."""


def read_panel(archive: Path, block: int, target: str) -> list[dict]:
    path = archive / f"block{block}" / target / "decisions.json"
    rows = json.loads(path.read_text())
    if len(rows) != 4 or {(v["arm"], v["generation"]) for v in rows} != set(
        product(diagnosis.ARMS, (1, 2))
    ):
        raise ValueError(f"incomplete or duplicated cases in {path}")
    return rows


def declare(folder: Path, live: bool, row: dict, seed: int) -> str:
    prompt = (
        diagnosis.TASK
        + row["parent"]
        + "\nYour proposed change: "
        + row["advice"]
        + "\nFor your intended replacement policy: "
        + KEY
    )
    ask = recorder(folder, live=live, choices={"intent": INTENTS})
    intent = ask(prompt, seed, ("intent",)).get("intent", "")
    if intent not in INTENTS:
        raise ValueError("missing declaration")
    return intent


def declarations(root: Path, live: bool) -> list[dict]:
    results = []
    for block in range(rep.BLOCKS):
        for d in trial.DOMAINS:
            for row in read_panel(root.parent / "diagnosis", block, d):
                index = len(results)
                folder = root / f"case{index:02}" / "intent"
                intent = declare(folder, live, row, 130000 + index)
                results.append(dict(block=block, target=d, intent=intent, **row))
        print("Declared", len(results), flush=True)
    (root / "intents.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--declare-only", action="store_true")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "self_check"
    declarations(root, args.live)


if __name__ == "__main__":
    main()
