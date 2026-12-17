"""Controlled follow-up: let the proposer choose only the ordered operator slots."""

import argparse
import json
from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from random import Random

import httpx
import numpy as np

from autonomous_discovery.arithmetic_trial import (
    POINTS,
    RANDOM_SEEDS,
    System,
    data,
    evaluate,
    portfolio,
    systems,
)
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.arithmetic import LEAVES, OPS, PREFIX, fit, table
from autonomous_discovery.revision_evaluation import held_out
from autonomous_discovery.revision_trial import HOST, MODEL

OPTIONS = tuple(OPS.values())


def schedule(slots: list[str]) -> list[list[str]]:
    if len(slots) != 6 or not all(op in OPTIONS for op in slots):
        raise ValueError("Expected six arithmetic operators")
    return [slots[:1], slots[1:3], slots[3:]]


def expand(ops: list[str]) -> Iterator[str]:
    if len(ops) > 3 or any(op not in OPTIONS for op in ops):
        raise ValueError("Invalid sketch")
    if not ops:
        yield from LEAVES
    for j, op in enumerate(ops):
        for left in expand(ops[:j]):
            for right in expand(ops[j + 1 :]):
                yield f"({left}{op}{right})"


def complete(sketches: list[list[str]], dev: np.ndarray) -> dict:
    """Use the same greedy selector as the free-text trial, preserving order."""
    candidates = [expr for sketch in sketches for expr in expand(sketch)]
    _, chosen = portfolio(dict.fromkeys(candidates), dev)
    covered = np.zeros(len(dev), dtype=bool)
    for source in chosen:
        a = table(source, range(1, dev.shape[1] + 1))
        w, ok = fit(a[:PREFIX], dev[:, :PREFIX])
        covered |= ok & (w @ a.T == dev).all(axis=1)
    return dict(
        cost=len(candidates),
        distinct=len(set(candidates)),
        solved=int(covered.sum()),
        chosen=chosen,
    )


def ask(prompt: str, seed: int, options: tuple[str, ...] = OPTIONS) -> list[str]:
    keys = list("abcdef")
    schema = dict(
        type="object",
        properties={k: dict(type="string", enum=options) for k in keys},
        required=keys,
        additionalProperties=False,
    )
    result = httpx.post(
        HOST + "/api/chat",
        timeout=180,
        trust_env=False,
        json=dict(
            model=MODEL,
            messages=[dict(role="user", content=prompt)],
            think=False,
            stream=False,
            format=schema,
            options=dict(seed=seed, temperature=0.7, num_ctx=4096, num_predict=256, num_batch=64),
        ),
    )
    result.raise_for_status()
    raw = result.json()
    if raw["done_reason"] != "stop":
        raise RuntimeError("Incomplete proposal")
    record = json.loads(raw["message"]["content"])
    return [record[k] for k in keys]


def _message(demo: list, history: list, order: tuple[str, ...]) -> str:
    return (
        "Pick operators to extrapolate the rows. Use fields a for one expression, b,c "
        "for a second and d,e,f for a third, in left-to-right infix order. "
        f"Choices: {' '.join(order)}. Each slot takes one operator. "
        "I try all parentheses and leaves n, x, 0, 1. Comparisons yield 0 or 1. "
        "Division and remainder by zero yield 0. Each row uses one expression "
        "summed over x=1..16 with fitted nonnegative integer weights of total at most 16. "
        "n starts at 1. Maximize extrapolated rows out of 63. Examples: "
        + json.dumps(demo)
        + "\nEarlier slots and cumulative coverage: "
        + json.dumps(history)
    )


def order_audit(dev: np.ndarray, replay: list[dict] | None = None) -> list[dict]:
    """First round only. Every operator occupies every position on either surface."""
    seed = RANDOM_SEEDS[0]
    rotations = [OPTIONS[i:] + OPTIONS[:i] for i in range(len(OPTIONS))]
    if replay is not None and len(replay) != len(rotations) ** 2:
        raise ValueError("Incomplete order audit")
    rows = []
    for order in rotations:
        prompt = _message(dev[::7, :24].tolist(), [], order)
        for schema in rotations:
            meta = dict(seed=seed, model=MODEL, prompt=prompt, schema=list(schema))
            if replay is not None:
                saved = replay[len(rows)]
                if any(saved.get(k) != v for k, v in meta.items()):
                    raise ValueError("Order audit mismatch")
                slots = saved["slots"]
            else:
                slots = ask(prompt, seed, schema)
            schedule(slots)
            rows.append(dict(**meta, slots=slots))
    return rows


def contest(
    dev: np.ndarray, seed: int, scramble: bool, replay: list[dict] | None = None
) -> list[dict]:
    """Scramble only the demonstrations. Keep the same development feedback."""
    demo = dev[::7, :24].tolist()
    if scramble:
        rng = Random(seed)
        for row in demo:
            rng.shuffle(row)
    attempts = []
    history = []
    sketches = []
    if replay is not None and len(replay) != 3:
        raise ValueError("Incomplete contest")
    for i in range(3):
        prompt = _message(demo, history, OPTIONS)
        if replay is not None:
            if replay[i]["prompt"] != prompt or replay[i]["seed"] != seed + i:
                raise ValueError("Replay mismatch")
            slots = replay[i]["slots"]
        else:
            slots = ask(prompt, seed + i)
        sketches.extend(schedule(slots))
        stats = complete(sketches, dev)
        history.append([slots, stats["solved"]])
        attempts.append(dict(prompt=prompt, seed=seed + i, slots=slots, **stats))
    return attempts


def followup() -> list[System]:
    rows = []
    for case in held_out(order=1, labels=16):
        if case.family != "ring":
            rows.append((case.family, case))
            if case.family == "permutation":
                rows.append(("cumulative", case))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--order-audit", action="store_true")
    args = parser.parse_args()
    dev = data(systems(False), range(1, 65))
    replay = json.loads(args.replay.read_text()) if args.replay else None
    if args.order_audit:
        audit = order_audit(dev, replay)
        payload = json.dumps(audit, sort_keys=True) + "\n"
        out = (
            ProjectConfig().data_processed_dir
            / "operators"
            / sha256(payload.encode()).hexdigest()[:16]
        )
        out.mkdir(parents=True, exist_ok=True)
        (out / "audit.json").write_text(payload)
        print(out, Counter(op for row in audit for op in row["slots"]))
        return
    if replay is not None and replay["model"] != MODEL:
        raise ValueError("Model mismatch")
    calls = {}
    arms = {}
    for seed in RANDOM_SEEDS:
        for arm in ("raw", "scrambled"):
            name = f"{arm}-{seed}"
            records = None if replay is None else replay["calls"][name]
            calls[name] = contest(dev, seed, arm == "scrambled", records)
            arms[name] = calls[name][-1]
            print(name, arms[name]["chosen"], flush=True)
    payload = json.dumps(dict(model=MODEL, calls=calls), sort_keys=True) + "\n"
    folder = (
        ProjectConfig().data_processed_dir
        / "operators"
        / sha256(payload.encode()).hexdigest()[:16]
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "calls.json").write_text(payload)
    for seed in (*RANDOM_SEEDS, *range(27)):
        rng = Random(seed)
        sketches = [s for _ in range(3) for s in schedule([rng.choice(OPTIONS) for _ in range(6)])]
        arms[f"random-{seed}"] = complete(sketches, dev)
    # Reference from the earlier symbolic search, unchanged.
    arms["symbolic"] = {"chosen": ["(n//x)", "(0==(n%x))", "(0==((1+n)%x))"]}
    (folder / "frozen.json").write_text(json.dumps(arms, sort_keys=True) + "\n")
    cases = followup()
    rows = data(cases, POINTS)
    report = {}
    for name, arm in arms.items():
        result = evaluate(arm["chosen"], rows, POINTS)
        report[name] = result
        print(name, dict(Counter(result["status"])))
    (folder / "report.json").write_text(json.dumps(report, sort_keys=True) + "\n")
    print(folder)


if __name__ == "__main__":
    main()
