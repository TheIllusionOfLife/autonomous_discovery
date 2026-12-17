"""Retain the draft from #33 and vary the parent line and intent line independently."""

import argparse
import json
import random

from autonomous_discovery import diagnosis, independent_tests, self_check
from autonomous_discovery.config import ProjectConfig
from autonomous_discovery.experience_trial import recorder


def prompts(task: independent_tests.Task, index: int) -> dict[str, str]:
    intent = "".join("I" if s > 0 else "D" for s in task.goal)
    draft = independent_tests.render(task.draft, task.names)
    parent = "Current priority (Python integer arithmetic): "
    context = diagnosis.TASK.removesuffix(parent)
    spec = self_check.describe(intent)
    explicit = " ".join(independent_tests.specification(task).splitlines()[1:])
    suffix = (
        "Idea: Implement a linear priority with the specified responses.\n"
        + self_check.NAMED_KEY
        + "\nYour declared intent: "
        + spec
        + f"\nDraft expression: {draft!r}\n"
        + "Check your draft against your intent. Repair errors if needed. "
        + diagnosis.SYNTAX
        + " Return only the expression in the rule field."
    )
    original = context + parent + "g+w-a-u\n" + suffix
    hidden = context + suffix
    variants = {
        "original": original,
        "hidden": hidden,
        "explicit": original.replace(spec, explicit),
        "explicit_hidden": hidden.replace(spec, explicit),
    }
    return dict(random.Random(190000 + index).sample(list(variants.items()), 4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = ProjectConfig().data_processed_dir / "independent_tests" / "ablation"
    rows = []
    for i, task in enumerate(independent_tests.tasks()[::2]):
        ask = recorder(root / f"case{i:02}", live=args.live)
        intent = "".join("I" if s > 0 else "D" for s in task.goal)
        results = {}
        for arm, prompt in prompts(task, i).items():
            rule = ask(prompt, 170000 + i, ("rule",)).get("rule", "")
            checks = self_check.inspect_rule(rule, intent, hidden=True)
            results[arm] = dict(rule=rule, **checks)
        rows.append(results)
        print("Completed", i + 1, flush=True)
    report = {k: sum(row[k]["match"] for row in rows) for k in rows[0]}
    (root / "summary.json").write_text(
        json.dumps(dict(matches=report, rows=rows), indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
