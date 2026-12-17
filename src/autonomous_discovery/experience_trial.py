"""Paired transfer pilot. Primary contrast: C vs A on new families after one repair.

B uses source transcripts, C extracted advice, D also rewrites the sampling
program. E and F repeat C and D without transcripts. No target feedback persists.
"""

import argparse
import ast
import json
import operator
import random
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import httpx

from autonomous_discovery.config import ProjectConfig

GRID = tuple(product(range(11), repeat=2))
DEFAULT = ("3*i+1", "i*i+2*i+3")
ARMS = "ABCDEF"
MODEL = "gemma4:26b"
DIGEST = "5571076f3d70050487b26b341705799e0ab29b808164f90d20d4cf84f699d251"
HOST = "http://127.0.0.1:11486"
type Ask = Callable[[str, int, tuple[str, ...]], dict[str, str]]
type Program = tuple[str, str]
type Sample = tuple[int, int, int]


@dataclass(frozen=True)
class Law:
    family: str
    values: tuple[int, ...]


def split(block: int) -> tuple[list[Law], list[Law], list[Law]]:
    """Disjoint parameters across histories, near transfers and far transfers."""
    sources = {
        "linear": lambda x, y, a, b: a * x + b * y,
        "residue": lambda x, y, a, b: (x + a * y) % (b + 3),
        "distance": lambda x, y, a, b: abs(x - y + a) + b,
    }
    targets = {
        "product": lambda x, y, a, b: (x + a) * (y + b),
        "quotient": lambda x, y, a, b: (x + a * y) // (b + 2),
        "envelope": lambda x, y, a, b: max(x + a, y + b),
        "xor": lambda x, y, a, b: (x + a) ^ (y + b),
    }
    history, near, far = [], [], []
    for index, (name, law) in enumerate((sources | targets).items()):
        params = list(product(range(1, 6), repeat=2))
        random.Random(301 + index).shuffle(params)
        for j, (a, b) in enumerate(params[3 * block : 3 * block + 3]):
            task = Law(name, tuple(law(x, y, a, b) for x, y in GRID))
            if name in targets:
                far.append(task)
            elif j == 2:
                near.append(task)
            else:
                history.append(task)
    return history, near, far


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.BitXor: operator.xor,
}
RULES = (
    "Use only Python integer expressions with small literals, + - * // % ^ (bitwise XOR), "
    "abs(t), min(s,t), max(s,t). No powers, conditions, prose or assignments."
)
GOAL = (
    "Infer one short integer formula f(x,y) from eight triples [x,y,f(x,y)]. "
    "It must work on ALL pairs x,y in 0..10. Tasks may have unrelated laws. " + RULES
)


def expression(source: str, *, max_literal: int = 100) -> Callable[..., int]:
    """Interpret a small arithmetic subset without executing generated Python."""
    if len(source) > 160:
        raise ValueError
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError from exc
    if len(list(ast.walk(tree))) > 60:
        raise ValueError

    def run(**env: int) -> int:
        def visit(node: ast.AST) -> int:
            match node:
                case ast.Constant(value=n) if type(n) is int and n <= max_literal:
                    return n
                case ast.Name(id=k) if k in env:
                    return env[k]
                case ast.UnaryOp(op=ast.USub(), operand=t):
                    return -visit(t)
                case ast.BinOp(left=l, op=op, right=r) if type(op) in OPS:
                    return OPS[type(op)](visit(l), visit(r))
                case ast.Call(func=ast.Name(id="abs"), args=[t], keywords=[]):
                    return abs(visit(t))
                case ast.Call(func=ast.Name(id=k), args=[a, b], keywords=[]) if k in (
                    "min",
                    "max",
                ):
                    return (min if k == "min" else max)(visit(a), visit(b))
                case _:
                    raise ValueError

        return visit(tree.body)

    return run


def score(law: Law, formula: str) -> tuple[int, Sample | str | None]:
    try:
        fn = expression(formula)
        errors = [
            (x, y, z) for (x, y), z in zip(GRID, law.values, strict=True) if fn(x=x, y=y) != z
        ]
    except (ValueError, ZeroDivisionError):
        return 0, "invalid"
    return len(GRID) - len(errors), errors[0] if errors else None


def observe(law: Law, program: Program) -> tuple[list[Sample], int]:
    samples = []
    seen = set()
    repairs = 0
    x = y = z = 0
    for i in range(8):
        try:
            px, py = (expression(s)(i=i, x=x, y=y, z=z) % 11 for s in program)
            if (px, py) in seen:
                raise ValueError
        except (ValueError, ZeroDivisionError):
            repairs += 1
            px, py = next(pair for pair in GRID if pair not in seen)
        x, y = px, py
        seen.add((x, y))
        z = law.values[11 * x + y]
        samples.append((x, y, z))
    return samples, repairs


def compact(data: object) -> str:
    return json.dumps(data, separators=(",", ":"))


def solve(ask: Ask, law: Law, seed: int, notes: str, program: Program) -> dict:
    samples, repairs = observe(law, program)
    prompt = f"{GOAL}\nNotebook: {notes}\nNew measurements: {compact(samples)}\nReturn formula."
    guesses, scores, feedback = [], [], []
    for attempt in range(2):
        guess = ask(prompt, seed + attempt, ("formula",)).get("formula", "")
        hits, error = score(law, guess)
        guesses.append(guess)
        scores.append(hits)
        feedback.append(error)
        if error is None:
            break
        prompt += f"\nRejected {guess!r}. Counterexample or error: {compact(error)}. Revise."
    return dict(
        seed=seed,
        samples=samples,
        repairs=repairs,
        guesses=guesses,
        scores=scores,
        feedback=feedback,
    )


def calibration() -> tuple[list[Law], list[Law], list[Law]]:
    """Exploratory easier block selected after inspecting pilot block zero."""

    def task(family: str, formula: str) -> Law:
        fn = expression(formula)
        return Law(family, tuple(fn(x=x, y=y) for x, y in GRID))

    source = [task("affine", s) for s in ("x", "y", "x+1", "2*y", "x-y", "x+y+1")]
    near = [task("affine", s) for s in ("y-1", "2*x+1")]
    far = [
        task(name, formula + offset)
        for name, formula in (
            ("product", "x*y"),
            ("xor", "(x^y)"),
            ("distance", "abs(x-y)"),
            ("min", "min(x,y)"),
        )
        for offset in ("", "+1")
    ]
    return source, near, far


def run_block(ask: Ask, block: int, *, diagnostic: bool = False) -> dict:
    source, near, far = calibration() if diagnostic else split(block)
    base = 64000 + 1000 * block
    history = [solve(ask, t, base + 2 * i, "", DEFAULT) for i, t in enumerate(source)]
    # Only the same observable experience is available for B, C and D.
    logs = compact(
        [{k: r[k] for k in ("samples", "guesses", "scores", "feedback")} for r in history]
    )
    arms = {"A": ("", DEFAULT), "B": (logs, DEFAULT)}
    for pair, experience in (("CD", logs), ("EF", "[]")):
        prompt = (
            f"{GOAL}\nPast trials (scores count correct predictions out of 121): "
            f"{experience}\nWrite concise transferable advice for future trials. "
            "Learn from successes and failures. Do not assume old laws repeat."
        )
        advice = ask(prompt, base + 20, ("advice",)).get("advice", "")
        arms[pair[0]] = (advice, DEFAULT)
        design = (
            f"{prompt}\nAdvice: {advice}\nNow improve the measurement program "
            f"px={DEFAULT[0]}, py={DEFAULT[1]}. Write two expressions px, py "
            "for eight distinct informative points, each evaluated modulo 11. "
            "Use index i=0..7 and optionally previous x,y,z (all initially 0), "
            "where z is the last observed output. Return expressions only."
        )
        reply = ask(design, base + 21, ("px", "py"))
        arms[pair[1]] = (advice, (reply.get("px", ""), reply.get("py", "")))
    rows = []
    for i, task in enumerate(near + far):
        seed = base + 100 + 2 * i
        for arm in random.Random(seed).sample(ARMS, len(ARMS)):
            row = solve(ask, task, seed, *arms[arm])
            rows.append(
                dict(
                    block=block,
                    task=i,
                    family=task.family,
                    split="near" if i < len(near) else "far",
                    arm=arm,
                    **row,
                )
            )
    return dict(history=history, arms=arms, rows=rows)


def summarize(rows: list[dict]) -> dict:
    results = {}
    for part in ("near", "far"):
        groups = {}
        for row in rows:
            if row["split"] == part:
                group = groups.setdefault((row["block"], row["task"]), {})
                if row["arm"] in group:
                    raise ValueError("duplicate arm")
                group[row["arm"]] = row
        if not groups or any(set(g) != set(ARMS) for g in groups.values()):
            raise ValueError("incomplete comparison")
        stats = {}
        for arm in ARMS:
            sample = [g[arm] for g in groups.values()]
            stats[arm] = dict(
                tasks=len(sample),
                first=sum(r["scores"][0] == 121 for r in sample),
                solved=sum(r["scores"][-1] == 121 for r in sample),
                calls=sum(len(r["scores"]) for r in sample),
                repairs=sum(r["repairs"] for r in sample),
                changed_samples=sum(
                    g[arm]["samples"] != g["A"]["samples"] for g in groups.values()
                ),
                invalid=sum(r["feedback"].count("invalid") for r in sample),
                point_accuracy=round(
                    sum(r["scores"][-1] for r in sample) / (121 * len(sample)), 5
                ),
            )
        paired = {}
        for a, b in ("CA", "BA", "DA", "CE", "DC", "DF", "FE"):
            pairs = [
                (g[a]["scores"][-1] == 121, g[b]["scores"][-1] == 121) for g in groups.values()
            ]
            paired[a + b] = dict(
                wins=pairs.count((True, False)), losses=pairs.count((False, True))
            )
        results[part] = dict(arms=stats, paired=paired)
    return results


def request(prompt: str, seed: int, fields: tuple[str, ...]) -> dict:
    return dict(
        model=MODEL,
        stream=False,
        think=False,
        messages=[{"role": "user", "content": prompt}],
        format={
            "type": "object",
            "properties": {f: {"type": "string"} for f in fields},
            "required": list(fields),
            "additionalProperties": False,
        },
        options=dict(
            seed=seed, temperature=0.5, num_ctx=4096, num_predict=256 if "advice" in fields else 96
        ),
    )


def recorder(
    folder: Path, *, live: bool, choices: dict[str, list[str]] | None = None
) -> Ask:
    folder.mkdir(parents=True, exist_ok=True)
    if live:
        models = httpx.get(HOST + "/api/tags", trust_env=False).raise_for_status().json()["models"]
        if not any(m["name"] == MODEL and m["digest"] == DIGEST for m in models):
            raise ValueError("pinned local model unavailable")
    index = 0

    def ask(prompt: str, seed: int, fields: tuple[str, ...]) -> dict[str, str]:
        nonlocal index
        path = folder / f"{index:04}.json"
        index += 1
        payload = request(prompt, seed, fields)
        for field, allowed in (choices or {}).items():
            payload["format"]["properties"][field]["enum"] = allowed
        if live and not path.exists():
            reply = (
                httpx.post(HOST + "/api/chat", json=payload, timeout=180, trust_env=False)
                .raise_for_status()
                .json()
            )
            record = dict(request=payload, response=reply, digest=DIGEST)
            path.with_suffix(".tmp").write_text(compact(record))
            path.with_suffix(".tmp").replace(path)
        record = json.loads(path.read_text())
        if record["request"] != payload or record.get("digest") != DIGEST:
            raise ValueError(f"record mismatch at {path}")
        reply = record["response"]
        if reply["done_reason"] != "stop":
            return {}
        obj = json.loads(reply["message"]["content"])
        if not isinstance(obj, dict) or not all(isinstance(obj.get(k), str) for k in fields):
            return {}
        return {k: obj[k] for k in fields}

    return ask


def costs(folder: Path, result: dict) -> dict:
    """Charge every recorded call once, separating shared preparation from testing."""
    labels = ["history" for r in result["history"] for _ in r["scores"]]
    labels.extend(["learned", "learned", "generic", "generic"])
    labels.extend(r["arm"] for r in result["rows"] for _ in r["scores"])
    totals = {}
    paths = sorted(folder.glob("[0-9]*.json"))
    for label, path in zip(labels, paths, strict=True):
        reply = json.loads(path.read_text())["response"]
        item = totals.setdefault(label, dict(calls=0, input=0, output=0, truncated=0))
        item["calls"] += 1
        item["input"] += reply["prompt_eval_count"]
        item["output"] += reply["eval_count"]
        item["truncated"] += int(reply["done_reason"] != "stop")
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="fill missing local Ollama calls")
    parser.add_argument(
        "--calibration", action="store_true", help="only run the easier diagnostic"
    )
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "transfer"
    if args.calibration:
        root = root / "calibration"
    rows = []
    for block in [3] if args.calibration else range(3):
        folder = root / f"block{block}"
        result = run_block(recorder(folder, live=args.live), block, diagnostic=args.calibration)
        result["costs"] = costs(folder, result)
        (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        rows.extend(result["rows"])
        print("Finished block", block, flush=True)
    report = json.dumps(summarize(rows), indent=2)
    (root / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
