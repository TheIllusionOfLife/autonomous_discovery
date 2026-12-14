"""Evolve small generator programs on a locked development set using local inference."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import lcm
from pathlib import Path

import httpx

from autonomous_discovery.audit_transfer import PILOT
from autonomous_discovery.blind_trial import Case, measure, spectrum, truth
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.proof_engine.revision import (
    BASE,
    Dictionary,
    Rule,
    compile_program,
    first_error,
    predict,
)

ROUNDS = 4
WIDTH = 3
ARMS = ("scores", "failures")
MODEL = "gemma4:e4b"
HOST = "http://127.0.0.1:11486"


@dataclass(frozen=True)
class Example:
    values: list[int]
    cycle: tuple[int, ...]


def batch(cases: list[Case], horizon: int) -> list[Example]:
    result = []
    for case in cases:
        values = [measure(case, n) for n in range(1, horizon + 1)]
        period = lcm(*(d for d, _ in spectrum(case)))
        cycle = tuple(truth(case, n) for n in range(1, period + 1))
        if any(value != cycle[i % period] for i, value in enumerate(values)):
            raise ArithmeticError("Independent observations disagree")
        result.append(Example(values, cycle))
    return result


@dataclass(frozen=True)
class Outcome:
    rule: Rule | None
    witness: int | None

    @property
    def status(self) -> str:
        if self.rule is None:
            return "rejected"
        return "wrong" if self.witness else "exact"


@dataclass(frozen=True)
class Score:
    source: str
    outcomes: list[Outcome]
    error: str | None = None

    @property
    def counts(self) -> dict[str, int]:
        return dict(Counter(o.status for o in self.outcomes))

    def summary(self) -> dict:
        return dict(program=self.source, counts=self.counts, error=self.error)


def fit_all(source: str, data: list[Example]) -> Score:
    try:
        program = compile_program(source)
    except ValueError as exc:
        return Score(source, [], str(exc))
    decoder = Dictionary(program, len(data[0].values))
    # Commit all predictions before any comparison with hidden cycles.
    rules = [decoder.fit(row.values) for row in data]
    outcomes = [
        Outcome(rule, first_error(rule, row.cycle) if rule is not None else None)
        for rule, row in zip(rules, data, strict=True)
    ]
    return Score(source, outcomes)


def select(history: list[Score]) -> Score:
    """Prioritize exact recoveries, then fewer errors. Incumbent wins ties."""
    return max(
        (s for s in history if not s.error),
        key=lambda s: (s.counts.get("exact", 0), -s.counts.get("wrong", 0)),
    )


def feedback(score: Score, data: list[Example]) -> list[dict]:
    """Show only development failure traces. Keep at most six per type."""
    quota = {"wrong": 6, "rejected": 6}
    examples = []
    seen = set()
    for o, row in zip(score.outcomes, data, strict=True):
        if not quota.get(o.status) or tuple(row.values) in seen:
            continue
        seen.add(tuple(row.values))
        quota[o.status] -= 1
        witness = None
        if o.witness and o.rule is not None:
            n = o.witness
            witness = [n, predict(o.rule, n), row.cycle[(n - 1) % len(row.cycle)]]
        examples.append(dict(values=row.values, witness=witness, status=o.status))
    return examples


def prompt(history: list[Score], examples: list[dict]) -> str:
    return (
        """You are designing a generator of mathematical hypotheses for unknown sequences.
Propose three different complete programs improving the incumbent. Use this language:
sum_of(K, W, [P % Q == R for d in range(L, U)], ...)
K is maximum number of terms. W is maximum total positive integer coefficient mass.
Each list creates binary features for integer input n >= 1. One to four lists allowed.
P is a polynomial in n and d, Q and R in d only. Allowed arithmetic: +, -, *, parentheses.
K,W,L,U are literal integers. Range uses Python semantics. Only the shown syntax is valid.
The common decoder sees the first 64 samples. It scans features in descending order of
nonzero count, taking the largest nonnegative coefficient fitting the residual without
overshooting at any sample. It rejects an incomplete fit. A hidden evaluator scores
the fitted rule on ALL positive n. Maximize exact count, breaking ties by fewer wrong.
Do not repeat programs. Include a brief diagnosis. A witness is [n, predicted, observed].
History:
"""
        + json.dumps([s.summary() for s in history])
        + "\nIncumbent: "
        + select(history).source
        + (
            "\nObserved failures (samples begin at n=1): " + json.dumps(examples)
            if examples
            else ""
        )
    )


def resolve_model(requested: str | None, replay: dict | None) -> str:
    if replay is not None:
        if requested and requested != replay["model"]:
            raise ValueError("Cannot relabel recorded proposals")
        return replay["model"]
    return requested or MODEL


def propose(message: str, seed: int, model: str) -> dict:
    schema = {
        "type": "object",
        "properties": {
            "diagnosis": {"type": "string"},
            "programs": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": WIDTH,
                "maxItems": WIDTH,
            },
        },
        "required": ["diagnosis", "programs"],
        "additionalProperties": False,
    }
    response = httpx.post(
        HOST + "/api/chat",
        timeout=None,
        trust_env=False,
        json={
            "model": model,
            "messages": [{"role": "user", "content": message}],
            "think": False,
            "stream": False,
            "format": schema,
            "options": {
                "seed": seed,
                "num_batch": 64,
                **({"num_gpu": 24} if model == "gemma4:26b" else {}),
                "num_ctx": 8192,
                "num_predict": 768,
                "temperature": 0.7,
            },
        },
    )
    response.raise_for_status()
    raw = response.json()
    if raw.get("done_reason") != "stop":
        raise RuntimeError(f"Incomplete inference: {raw.get('done_reason')}")
    return {
        "reply": json.loads(raw["message"]["content"]),
        "tokens": raw["eval_count"],
        "input_tokens": raw["prompt_eval_count"],
    }


def checkpoint(path: Path, index: int, arm: str, seed: int, message: str) -> dict | None:
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    if index == len(lines):
        return None
    saved = json.loads(lines[index])
    if (saved["arm"], saved["seed"], saved["prompt"]) != (arm, seed, message):
        raise ValueError("Checkpoint does not match reconstructed prompt")
    return saved["response"]


def develop(
    data: list[Example], replay: dict | None = None, log: Path | None = None, model: str = MODEL
) -> dict:
    baseline = fit_all(BASE, data)
    histories = {arm: [baseline] for arm in ARMS}
    calls = []
    for i in range(ROUNDS):
        for arm in ARMS:
            history = histories[arm]
            examples = feedback(select(history), data) if arm == "failures" else []
            message = prompt(history, examples)
            seed = 20261214 + i
            if replay is None:
                response = checkpoint(log, len(calls), arm, seed, message) if log else None
                if response is None:
                    response = propose(message, seed, model)
                    if log:
                        with log.open("a") as stream:
                            print(
                                json.dumps(
                                    dict(arm=arm, seed=seed, prompt=message, response=response)
                                ),
                                file=stream,
                            )
            else:
                saved = replay["calls"][len(calls)]
                if (saved["arm"], saved["prompt"], saved["seed"]) != (arm, message, seed):
                    raise ValueError("Trace does not match reconstructed prompt")
                response = saved["response"]
            programs = response["reply"]["programs"]
            if (
                not isinstance(programs, list)
                or len(programs) != WIDTH
                or not all(isinstance(p, str) for p in programs)
            ):
                raise ValueError("Malformed model batch")
            calls.append(dict(arm=arm, seed=seed, prompt=message, response=response))
            history.extend(fit_all(p, data) for p in programs)
            print(i + 1, arm, select(history).summary(), flush=True)
    return {
        "calls": calls,
        "histories": {a: [s.summary() for s in h] for a, h in histories.items()},
        "winners": {a: select(h).source for a, h in histories.items()},
    }


def submissions(trace: dict) -> dict[str, list[str]]:
    """Export model code alone, without derived winners or verdicts."""
    calls = trace["calls"]
    expected = list(ARMS) * ROUNDS
    if [call["arm"] for call in calls] != expected:
        raise ValueError("Incomplete or misordered trial")
    result = {arm: [] for arm in ARMS}
    for call in calls:
        programs = call["response"]["reply"]["programs"]
        if (
            not isinstance(programs, list)
            or len(programs) != WIDTH
            or not all(isinstance(s, str) for s in programs)
        ):
            raise ValueError("Malformed model batch")
        result[call["arm"]].extend(programs)
    return result


def pilot_cases() -> list[Case]:
    raw = (ProjectConfig().data_processed_dir / "blind_trial" / PILOT / "trial.json").read_bytes()
    if sha256(raw).hexdigest()[:16] != PILOT:
        raise ValueError("Development data mismatch")
    return [
        Case(r["case"]["family"], tuple(r["case"]["system"])) for r in json.loads(raw)["records"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL, "gemma4:26b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path)
    mode.add_argument(
        "--checkpoint", type=Path, help="Directory for resumable model-specific calls"
    )
    args = parser.parse_args()
    replay = json.loads(args.replay.read_text()) if args.replay else None
    model = resolve_model(args.model, replay)
    if replay is None:
        tags = httpx.get(HOST + "/api/tags", trust_env=False).raise_for_status().json()
        digest = next(m["digest"] for m in tags["models"] if m["name"] == model)
    else:
        digest = replay["model_digest"]
    log = None
    if args.checkpoint:
        args.checkpoint.mkdir(exist_ok=True, parents=True)
        log = args.checkpoint / f"{digest}.jsonl"
    trace = develop(batch(pilot_cases(), 64), replay, log, model)
    trace.update(model=model, model_digest=digest, pilot=PILOT)
    raw = json.dumps(trace, indent=2, sort_keys=True) + "\n"
    path = ProjectConfig().data_processed_dir / "revision" / sha256(raw.encode()).hexdigest()[:16]
    path.mkdir(parents=True, exist_ok=True)
    (path / "development.json").write_text(raw)
    (path / "proposals.json").write_text(
        json.dumps(submissions(trace), indent=2, sort_keys=True) + "\n"
    )
    print(path / "development.json")
    print(path / "proposals.json")


if __name__ == "__main__":
    main()
