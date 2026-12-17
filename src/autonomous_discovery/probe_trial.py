"""Search on small ceilings, freeze proposals, then compare on untouched inputs."""

import argparse
import json
import subprocess
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random

import httpx

from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.nullity_certificate import certify
from autonomous_discovery.proof_engine.nullity_search import discover, nullity
from autonomous_discovery.proof_engine.probe_policy import Policy
from autonomous_discovery.revision_trial import HOST, MODEL

TRAIN = (5, 6, 7, 8, 9)
FIELDS = ("index", "count", "low", "high", "overrun", "divisors", "direct", "reverse")
BATCH = 4
ROUNDS = 3
SEED = 251216
# Only pure scalar computations are memoized. Each policy pays separately.
_scalar = lru_cache(maxsize=65536)(nullity)


def compare(policies: dict[str, list[int]], m: int, inputs: Iterable[int]) -> dict:
    plans = {"baseline": None, **{k: Policy.parse(x) for k, x in policies.items()}}
    if "baseline" in policies:
        raise ValueError("Reserved baseline name")
    rows = {
        name: dict(
            policy=policies.get(name),
            tested=0,
            certified=0,
            total=0,
            worst=0,
            wins=0,
            ties=0,
            losses=0,
            regression=None,
        )
        for name in plans
    }
    for f in inputs:
        if not 0 < f < 2 ** (m + 1) or f % 2 == 0:
            raise ValueError("Input outside the model")
        for name, policy in plans.items():
            answers = {}

            def observe(q):
                if q in answers or not 0 < q < 2**m:
                    raise ArithmeticError("Invalid query")
                answers[q] = _scalar(f, q)
                return answers[q]

            run = discover(m, observe, prune=True, policy=policy)
            certify(m, run.terms, answers)
            if policy is None:
                baseline = run
            if run.terms != baseline.terms or run.probes != tuple(answers):
                raise ArithmeticError(f"Inconsistent terms or probes at {m=} {f=}")
            row = rows[name]
            extra = run.queries - baseline.queries
            row["tested"] += 1
            row["certified"] += 1
            row["total"] += run.queries
            row["worst"] = max(row["worst"], run.queries)
            row["wins" if extra < 0 else "losses" if extra > 0 else "ties"] += 1
            if extra > 0 and (not row["regression"] or extra > row["regression"]["extra"]):
                row["regression"] = dict(
                    m=m, f=f, extra=extra, probes=run.probes, baseline=baseline.probes
                )
    return rows


def assess(raw: list[int], ceilings: tuple[int, ...]) -> dict:
    rows = [
        compare({"candidate": raw}, m, range(1, 2 ** (m + 1), 2))["candidate"] for m in ceilings
    ]
    return dict(
        total=sum(row["total"] for row in rows),
        worst=max(row["worst"] for row in rows),
        losses=sum(row["losses"] for row in rows),
        regression=max(
            (r["regression"] for r in rows if r["regression"]),
            key=lambda r: r["extra"],
            default=None,
        ),
    )


def propose(prompt: str, seed: int, *, model: str = MODEL) -> list:
    props = {
        key: dict(type="integer", enum=list(range(-4, 5)) if i < 6 else [0, 1])
        for i, key in enumerate(FIELDS)
    }
    schema = dict(
        type="object", properties=props, required=list(FIELDS), additionalProperties=False
    )
    result = httpx.post(
        HOST + "/api/chat",
        timeout=180,
        trust_env=False,
        json=dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            think=False,
            stream=False,
            format=dict(type="array", items=schema, minItems=BATCH, maxItems=BATCH),
            options=dict(seed=seed, temperature=0.75, num_ctx=4096, num_predict=1024),
        ),
    )
    result.raise_for_status()
    body = result.json()
    if body.get("done_reason") != "stop":
        raise RuntimeError("Incomplete proposal")
    items = json.loads(body["message"]["content"])
    return [[item[k] for k in FIELDS] for item in items]


def search(
    generate: Callable, ceilings: tuple[int, ...] = TRAIN, rounds: int = ROUNDS, seed: int = SEED
) -> dict:
    attempts = []
    for step in range(rounds):
        prompt = (
            "Design four distinct probe policies minimizing TOTAL measurements over all binary "
            f"polynomials, degree ceilings {ceilings}. Hidden factors of degree k cost at least k "
            "of a shrinking budget R. At each step choose exponent i from 1..m covering some new "
            "degrees k dividing i with k<=R. After probing 2^i-1, all such factors are extracted "
            "and R drops by their mass. Large groups save scans but extraction tries prime "
            "divisions of i then of 2^k-1. Maximize a weighted sum, ties favor smaller i. "
            "Choose six integer coefficients -4..4 for i, number of new degrees, min new degree, "
            "max new degree, max(0,i-R), number of divisors of i. Then two flags: direct=1 "
            "skips reducing i and divides 2^i-1 directly, reverse=1 tries largest primes first. "
            "Use prior results to lower total and avoid worst regression against ascending "
            "upper-half scans. Do not duplicate proposals. Previous results in field order "
            f"{FIELDS}: " + json.dumps(attempts)
        )
        batch = generate(prompt, seed + step)
        if not isinstance(batch, list) or len(batch) != BATCH:
            raise ValueError("Wrong batch size")
        for raw in batch:
            try:
                score = assess(raw, ceilings)
            except ValueError as exc:
                score = dict(rejected=str(exc))
            attempts.append(dict(policy=raw, **score))
    winner = min(
        (x for x in attempts if "total" in x), key=lambda x: (x["total"], x["worst"], x["losses"])
    )
    return dict(attempts=attempts, winner=winner["policy"], score=winner["total"])


def panel() -> Iterator[tuple[int, list[int]]]:
    """Common exact-degree samples, independent of proposal seeds."""
    rng = Random(SEED + 200)
    for m in range(17, 33):
        yield m, [(1 << m) + 2 * x + 1 for x in rng.sample(range(1 << (m - 1)), 128)]


def replay_case(m: int, f: int, policy: Policy | None = None) -> str:
    """Generate proof obligations from integer measurements, never from model text."""
    if (
        type(m) is not int
        or not 1 <= m <= 5
        or type(f) is not int
        or not 0 < f < 2 ** (m + 1)
        or f % 2 == 0
    ):
        raise ValueError("Expected a small binary stencil")
    answers = {}

    def observe(n):
        answers[n] = nullity(f, n)
        return answers[n]

    result = discover(m, observe, prune=True, policy=policy)
    order = certify(m, result.terms, answers)
    weights = "".join(f"if d = {d} then {w} else " for d, w in result.terms)
    return f"""
namespace Example{f}
def w : Weights := fun {"d" if weights else "_"} => {weights}0
def qs : List Nat := {list(answers)}
def ys : List Nat := {list(answers.values())}
theorem found (a : Weights) (h : Model {m} a) (seen : qs.map (response {m} a) = ys) :
    ∀ n, response {m} a n = response {m} w n := by
  apply replay h seen (fun d => List.idxOf d {list(order)})
  all_goals decide
#print axioms found
end Example{f}
"""


def prove_small(raw: list[int], root: Path) -> dict:
    """Kernel-check all 32 stencils at m=5 using the earlier recovery theorem."""
    policy = Policy.parse(raw)
    project = ProjectConfig().lean_project_dir
    source = (project / "NullityRecovery.lean").read_text() + "\nopen NullityRecovery\n"
    cases = range(1, 64, 2)
    source += "".join(replay_case(5, f, policy) for f in cases)
    path = root / ("Replay" + sha256(source.encode()).hexdigest()[:16] + ".lean")
    path.write_text(source)
    run = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(path.resolve())],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=180,
    )
    log = run.stdout + run.stderr
    if (
        run.returncode
        or "sorryAx" in log
        or "native_decide" in log
        or any(f"'Example{f}.found'" not in log for f in cases)
    ):
        raise RuntimeError(f"Lean replay failed: {log[:2000]}")
    return dict(checked=len(cases), source=path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(MODEL, "gemma4:26b"),
        default=MODEL,
        help="Ollama proposer or source of replayed proposals",
    )
    parser.add_argument("--replay", help="JSON array of 12 numeric proposals from a prior run")
    parser.add_argument("--seed", type=int, default=SEED, help="First proposal seed only")
    parser.add_argument("--panel", action="store_true", help="Use the shared transfer sample")
    parser.add_argument(
        "--lean", action="store_true", help="Kernel-check the selected model policy at m=5"
    )
    args = parser.parse_args()
    rng = Random(args.seed)
    fixed = [
        [*w, d, r]
        for w in ([-1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0])
        for d in (0, 1)
        for r in (0, 1)
    ]

    def batches(raw):
        if not isinstance(raw, list) or len(raw) != ROUNDS * BATCH:
            raise ValueError("Expected 12 proposals")
        return lambda _, seed: raw[(seed - args.seed) * BATCH : (seed - args.seed + 1) * BATCH]

    sources = dict(
        model=batches(json.loads(args.replay))
        if args.replay
        else partial(propose, model=args.model),
        random=lambda *_: [
            [rng.randint(-4, 4) for _ in range(6)] + [rng.randrange(2), rng.randrange(2)]
            for _ in range(BATCH)
        ],
        simple=batches(fixed),
    )
    report = dict(model=args.model, seed=args.seed, train=TRAIN, searches={}, evaluations={})
    root = ProjectConfig().data_processed_dir / "probe-policy"
    root.mkdir(parents=True, exist_ok=True)

    def save():
        data = json.dumps(report, sort_keys=True) + "\n"
        path = root / (sha256(data.encode()).hexdigest()[:16] + ".json")
        path.write_text(data)
        print(path, flush=True)

    for name, source in sources.items():
        record = search(source, seed=args.seed)
        report["searches"][name] = record
        print(name, record["winner"], record["score"], flush=True)
    save()
    winners = {name: s["winner"] for name, s in report["searches"].items()}
    if args.lean:
        report["lean"] = prove_small(winners["model"], root)
        print(report["lean"], flush=True)
    held = Random(SEED + 100)
    cases = (
        panel()
        if args.panel
        else (
            (15, range(1, 1 << 16, 2)),
            (16, range((1 << 16) + 1, 1 << 17, 2)),
            (60, [(held.getrandbits(60) << 1) | 1 for _ in range(256)]),
        )
    )
    for m, inputs in cases:
        rows = compare(winners, m, inputs)
        report["evaluations"][m] = rows
        print(
            m,
            {key: (r["total"] / r["tested"], r["worst"], r["losses"]) for key, r in rows.items()},
            flush=True,
        )
    save()


if __name__ == "__main__":
    main()
