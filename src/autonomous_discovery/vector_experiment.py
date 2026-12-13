"""Run the vector product experiment with optional local model proposals."""

import argparse
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import httpx

from autonomous_discovery.config import LLMConfig, ProjectConfig
from autonomous_discovery.counterexample_filter.vector_span import (
    FEATURES,
    OPS,
    Hypothesis,
    Observation,
    Result,
    Trial,
    discover,
    examples,
    parse_proposal,
)

INITIAL = Hypothesis("fixed", "eq", "one", 1)


def feedback(trace: list[Trial]) -> str:
    if any(t.counterexample is None for t in trace):
        raise ValueError("Only rejected hypotheses belong in feedback")
    rejected = []
    for trial in trace:
        record = asdict(trial)
        deficit = record["counterexample"].pop("deficit")
        record["counterexample"]["equal"] = deficit == 0
        rejected.append(record)
    return """Find when the linear span of a Cartesian product of nonempty vector sets
equals the product of their linear spans over F_p. Propose a rule true iff at most
limit factors satisfy (left op right). Features of each factor are:
one=1, fixed=1 for a singleton nonzero vector and 0 otherwise, size=cardinality,
nonzero=count of nonzero vectors, rank=linear rank of all vectors.
sum_size, sum_rank, difference_size, difference_rank measure cardinality and rank
of all pairwise sums or differences (include equal pairs).
Use eq, lt or gt. Return JSON keys left, op, right, limit. Do not repeat a
refuted rule. Previous rules with counterexamples and ground truth equal:
""" + json.dumps(rejected)


def propose(config: LLMConfig, trace: list[Trial]) -> Hypothesis:
    schema = {
        "type": "object",
        "properties": {
            "left": {"type": "string", "enum": FEATURES},
            "right": {"type": "string", "enum": FEATURES},
            "op": {"type": "string", "enum": list(OPS)},
            "limit": {"type": "integer", "minimum": 0, "maximum": 2},
        },
        "required": ["left", "op", "right", "limit"],
        "additionalProperties": False,
    }
    response = httpx.post(
        f"{config.ollama_base_url}/api/chat",
        json={
            "model": config.model_name,
            "stream": False,
            "think": False,
            "messages": [{"role": "user", "content": feedback(trace)}],
            "format": schema,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_predict": config.max_tokens,
                "num_ctx": 4096,
            },
        },
        timeout=config.timeout,
        trust_env=False,
    )
    response.raise_for_status()
    payload = response.json()
    content = payload["message"]["content"]
    if not content.strip():
        raise ValueError(f"No hypothesis returned (finish reason: {payload.get('done_reason')})")
    return parse_proposal(json.loads(content))


def score(rows: Iterable[Observation], rules: dict[str, Hypothesis]) -> dict:
    total = unequal = 0
    errors = dict.fromkeys(rules, 0)
    deficit_errors = dict.fromkeys(rules, 0)
    for row in rows:
        total += 1
        unequal += not row.equal
        for name, rule in rules.items():
            predicted = rule.predict_deficit(row)
            errors[name] += (predicted == 0) != row.equal
            deficit_errors[name] += predicted != row.deficit
    return {"total": total, "unequal": unequal, "errors": errors, "deficit_errors": deficit_errors}


def read_replay(path: Path) -> tuple[str, list[Hypothesis]]:
    """Read proposals only. Ignore saved verdicts and compute them afresh."""
    try:
        model = json.loads(path.read_text())["model"]
        name, trace = model["name"], model["trace"]
        if not isinstance(name, str) or not name or not isinstance(trace, list):
            raise ValueError("Invalid replay metadata")
        if not 2 <= len(trace) <= 6 or parse_proposal(trace[0]["rule"]) != INITIAL:
            raise ValueError("Expected the baseline followed by one to five proposals")
        return name, [parse_proposal(t["rule"]) for t in trace[1:]]
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid replay report") from exc


def save_report(directory: Path, report: dict) -> Path:
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    path = directory / f"experiment-{hashlib.sha256(data).hexdigest()[:20]}.json"
    directory.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--replay", type=Path, help="Replay only rules from a model report")
    source.add_argument("--model", help="Installed Ollama model, optional")
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    train = list(examples(3, 2, 2, max_size=3))
    search = discover(train, INITIAL)
    winner = search.winner
    if winner is None:
        raise RuntimeError("No matching hypothesis in search space")
    report = {"search": asdict(search)}
    rules = {"scalar": INITIAL, "search": winner}
    output = ProjectConfig().data_processed_dir / "vector"
    if args.model or args.replay:
        name, saved = read_replay(args.replay) if args.replay else (args.model, [])
        model = Result([search.trace[0]])
        config = LLMConfig(ollama_base_url=f"http://127.0.0.1:{args.port}", model_name=name)
        candidates = saved if args.replay else (propose(config, model.trace) for _ in range(5))
        for rule in candidates:
            trial = Trial(rule, next((r for r in train if rule.predict(r) != r.equal), None))
            model.trace.append(trial)
            print(trial, flush=True)
            if trial.counterexample is None:
                break
        report["model"] = {"name": name, **asdict(model)}
        hybrid = discover(train, INITIAL, proposals=(t.rule for t in model.trace[1:]))
        if hybrid.winner is None:
            raise RuntimeError("No consistent repair")
        report["hybrid"] = asdict(hybrid)
        rules["hybrid"] = hybrid.winner
        rules["model_last"] = model.trace[-1].rule
    # Freeze the rules before exposing any new observations.
    report["training"] = score(train, rules)
    report["held_out"] = {}
    for p, width, count, cap in [
        (2, 2, 3, None),
        (2, 3, 2, None),
        (5, 2, 2, 2),
        (2, 2, 4, None),
        (3, 2, 3, 2),
    ]:
        key = f"p={p},width={width},factors={count},max_size={cap}"
        result = score(examples(p, width, count, max_size=cap), rules)
        report["held_out"][key] = result
        print(key, result, flush=True)
    print(save_report(output, report))


if __name__ == "__main__":
    main()
