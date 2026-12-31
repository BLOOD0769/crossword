"""Reproduce the five training rounds and the three held-out puzzles."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, timedelta
import json
from pathlib import Path

from check_puzzle import check
from crossword import PERSONAS, Policy, create, judge, load_edition

ROOT = Path(__file__).resolve().parent
TRAIN_DATES = tuple(f"2026-12-{day}" for day in range(23, 28))
FINAL_DATES = ("2026-12-28", "2026-12-29", "2026-12-30")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_edition(edition: Path, news_date: str, puzzle_id: str, policy: Policy, seed: int):
    source = json.loads((edition / f"{news_date}.json").read_text(encoding="utf-8"))
    articles = load_edition(source, news_date)
    puzzle, choices = create(articles, news_date, puzzle_id, policy, seed)
    feedback = judge(puzzle, articles)
    errors = check(puzzle)
    if errors:
        raise ValueError(f"{puzzle_id} ({news_date}): " + "; ".join(errors))
    return puzzle, choices, feedback


def scores(puzzle: dict) -> dict[str, int]:
    return {play["persona"]: play["words_solved"] for play in puzzle["plays"]}


def performance(values: list[int]) -> dict:
    return {
        "persona_plays": len(values),
        "in_target": sum(5 <= count <= 6 for count in values),
        "mean_distance_to_target_band": round(
            sum(max(5 - count, 0, count - 6) for count in values) / len(values), 3
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", type=Path, default=ROOT / "news")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--train", nargs=5, default=TRAIN_DATES, metavar="DATE")
    parser.add_argument("--final", nargs=3, default=FINAL_DATES, metavar="DATE")
    parser.add_argument("--submission-date", default="2026-12-31", metavar="DATE")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        train = tuple(date.fromisoformat(day).isoformat() for day in args.train)
        final = tuple(date.fromisoformat(day).isoformat() for day in args.final)
        prior_day = (date.fromisoformat(args.submission_date) - timedelta(days=1)).isoformat()
    except ValueError as error:
        parser.error(str(error))
    if len(set(train + final)) != 8:
        parser.error("the five training dates and three held-out dates must all differ")
    if prior_day not in final:
        parser.error(f"the final dates must include {prior_day}, the day before submission")

    policy = Policy()
    log = []
    for n, day in enumerate(train, start=1):
        puzzle_id = f"round-{n}"
        puzzle, choices, feedback = run_edition(args.news, day, puzzle_id, policy, args.seed)
        update = policy.learn(feedback, choices)
        log.append({
            "round": n,
            "news_date": day,
            "words_solved": scores(puzzle),
            "gave_up": {play["persona"]: play["gave_up"] for play in puzzle["plays"]},
            "clue_modes": dict(sorted(Counter(clue.mode for _, clue in choices.values()).items())),
            "entries": {word_id: {"mode": clue.mode, "topic": candidate.article.topic}
                        for word_id, (candidate, clue) in choices.items()},
            "update": update,
        })
        write_json(args.out / "training" / f"{puzzle_id}.json", puzzle)
        print(f"{puzzle_id} {day}: {list(scores(puzzle).values())}", flush=True)
    write_json(args.out / "improvement-log.json", log)

    frozen_state = policy.state()
    write_json(args.out / "creator-state.json", frozen_state)
    comparisons = []
    for n, day in enumerate(final, start=1):
        puzzle, _, _ = run_edition(args.news, day, f"final-{n}", policy, args.seed)
        baseline, _, _ = run_edition(args.news, day, f"baseline-{n}", Policy(), args.seed)
        comparisons.append({
            "news_date": day,
            "baseline": scores(baseline),
            "trained": scores(puzzle),
        })
        write_json(args.out / f"final-{n}.json", puzzle)
        write_json(args.out / "baseline" / f"baseline-{n}.json", baseline)
        print(f"final-{n} {day}: {list(scores(puzzle).values())} (baseline {list(scores(baseline).values())})",
              flush=True)

    if policy.state() != frozen_state:
        raise RuntimeError("held-out evaluation changed creator state")
    write_json(args.out / "held-out-comparison.json", {
        "target": [5, 6],
        "persona_order": list(PERSONAS),
        "per_date": comparisons,
        "summary": {
            version: performance([count for item in comparisons for count in item[version].values()])
            for version in ("baseline", "trained")
        },
    })


if __name__ == "__main__":
    main()
