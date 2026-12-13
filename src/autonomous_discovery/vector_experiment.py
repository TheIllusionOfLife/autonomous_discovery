"""Run the vector product experiment with optional local model proposals."""

import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict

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
    return """Find when the linear span of a Cartesian product of nonempty vector sets
equals the product of their linear spans over F_p. Propose a rule true iff at most
limit factors satisfy (left op right). Features of each factor are:
one=1, fixed=1 for a singleton nonzero vector and 0 otherwise, size=cardinality,
nonzero=count of nonzero vectors, rank=linear rank of all vectors.
sum_size, sum_rank, difference_size, difference_rank measure cardinality and rank
of all pairwise sums or differences (include equal pairs).
Use eq, lt or gt. Return JSON keys left, op, right, limit. Do not repeat a
refuted rule. Previous rules with counterexamples and ground truth equal:
""" + json.dumps([asdict(t) for t in trace])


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
    return parse_proposal(json.loads(response.json()["message"]["content"]))


def score(rows: Iterable[Observation], rules: dict[str, Hypothesis]) -> dict:
    total = unequal = 0
    errors = dict.fromkeys(rules, 0)
    for row in rows:
        total += 1
        unequal += not row.equal
        for name, rule in rules.items():
            errors[name] += rule.predict(row) != row.equal
    return {"total": total, "unequal": unequal, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Installed Ollama model, optional")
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
    output.mkdir(parents=True, exist_ok=True)
    if args.model:
        config = LLMConfig(ollama_base_url=f"http://127.0.0.1:{args.port}", model_name=args.model)
        model = Result([search.trace[0]])
        for _ in range(5):
            rule = propose(config, model.trace)
            trial = Trial(rule, next((r for r in train if rule.predict(r) != r.equal), None))
            model.trace.append(trial)
            print(trial, flush=True)
            if trial.counterexample is None:
                break
        report["model"] = {"name": args.model, **asdict(model)}
        rules["model_last"] = model.trace[-1].rule
    # Freeze the rules before exposing any new observations.
    report["training"] = score(train, rules)
    report["held_out"] = {}
    for p, width, count, cap in [(2, 2, 3, None), (2, 3, 2, None), (5, 2, 2, 2)]:
        key = f"p={p},width={width},factors={count},max_size={cap}"
        result = score(examples(p, width, count, max_size=cap), rules)
        report["held_out"][key] = result
        print(key, result, flush=True)
    path = output / ("model.json" if args.model else "symbolic.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
