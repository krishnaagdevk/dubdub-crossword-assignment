"""python -m crossword train   5 rounds, the creator learns after each
python -m crossword final   3 unseen days with the frozen creator (--compare adds the baseline)
python -m crossword all     both, plus the comparison
python -m crossword evaluate   trained against untrained creator on 10 more days
python -m crossword ablate     the same 10 days with only half of the learning
python -m crossword ui      build output/report.html and open it in the browser
"""
import argparse
import itertools
import json
import sys
import webbrowser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from check_puzzle import check

from . import creator, learn, news, player, report
from .llm import chat_json

OUT = Path("output")
FIELDS = ("id", "direction", "row", "col", "answer", "clue", "topic", "source")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_day(day, state, puzzle_id, path, llm):
    """Create, play, validate with the official checker, save."""
    articles = news.fetch_day(day)
    rows, words = creator.create(articles, state, llm, seed=date.fromisoformat(day).toordinal())
    with ThreadPoolExecutor() as pool:  # personas are independent, so play in parallel
        plays = list(pool.map(lambda persona: player.play(persona, articles, words, llm), player.PERSONAS))
    puzzle = {"puzzle_id": puzzle_id, "news_date": day, "grid": rows,
              "words": [{k: w[k] for k in FIELDS} for w in words], "plays": plays}
    errors = check(puzzle)
    if errors:
        raise SystemExit(f"{puzzle_id} failed check_puzzle: {errors}")
    write_json(path, puzzle)
    return words, plays


def scores(plays):
    return {p["persona"]: p["words_solved"] for p in plays}


def distance(all_scores):
    """Mean number of words outside the 5-6 band. 0 is perfect."""
    values = [v for s in all_scores for v in s.values()]
    return sum(max(5 - v, 0, v - 6) for v in values) / len(values)


def describe(words):
    mix = Counter(w["access"] for w in words)
    return f"{mix['open']} open, {mix['closed']} closed"


def plan(state):
    closed = learn.ideal_mix(state)
    return f"{8 - closed} open clues, {closed} closed clues"


def train(days, llm=chat_json):
    state = learn.new_state()
    entries = []
    for i, day in enumerate(days, 1):
        print(f"Round {i} ({day})...", flush=True)
        words, plays = run_day(day, state, f"round-{i}", OUT / "rounds" / f"round-{i}.json", llm)
        old_lessons, old_plan = state["lessons"], plan(state)
        old_rates = {k: learn.pooled(state, k) for k in learn.PRIOR}
        learn.record(state, words, plays)
        diagnosis = learn.reflect(state, words, plays, llm)
        entries.append({
            "round": i, "news_date": day, "player_fingerprint": player.fingerprint(),
            "solved": scores(plays), "verdict": {k: learn.verdict(v) for k, v in scores(plays).items()},
            "outside_band": distance([scores(plays)]), "word_mix_used": describe(words), "diagnosis": diagnosis,
            "changes": {
                "target_mix": {"before": old_plan, "after": plan(state)},
                "solve_rates": {k: [round(v, 2), round(learn.pooled(state, k), 2)] for k, v in old_rates.items()
                                if abs(v - learn.pooled(state, k)) >= 0.005},
                "lessons_added": [x for x in state["lessons"] if x not in old_lessons],
                "lessons_removed": [x for x in old_lessons if x not in state["lessons"]],
            }})
        print(f"  solved {scores(plays)}")
        # Saved every round so an interrupted run still leaves a log behind.
        write_json(OUT / "policy.json", state)
        write_log(entries)


def write_log(entries):
    write_json(OUT / "improvement_log.json", entries)
    blocks = ["# Improvement log\n\nWritten by the code. The player fingerprint must stay the same in every round."]
    for e in entries:
        c = e["changes"]
        blocks.append("\n".join([
            f"## Round {e['round']} ({e['news_date']})\n",
            "- Solved: " + ", ".join(f"{k} {v}/8 ({e['verdict'][k]})" for k, v in e["solved"].items()),
            f"- Mean words outside the 5-6 band: {e['outside_band']:.2f}",
            f"- Words used: {e['word_mix_used']}",
            f"- Player fingerprint: {e['player_fingerprint']}",
            f"- Diagnosis: {e['diagnosis']}",
            "\nWhat the creator changed:\n",
            f"- Target mix: {c['target_mix']['before']} -> {c['target_mix']['after']}",
            *[f"- Estimated solve rate, {k}: {a:.2f} -> {b:.2f}" for k, (a, b) in c["solve_rates"].items()],
            *[f"- Lesson added: {x}" for x in c["lessons_added"]],
            *[f"- Lesson removed: {x}" for x in c["lessons_removed"]]]))
    (OUT / "improvement_log.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def final(days, compare, llm=chat_json):
    policy = OUT / "policy.json"
    if not policy.exists():
        raise SystemExit("Run `python -m crossword train` first.")
    state = json.loads(policy.read_text(encoding="utf-8"))
    seen_path = OUT / "improvement_log.json"
    seen = {e["news_date"] for e in json.loads(seen_path.read_text(encoding="utf-8"))} if seen_path.exists() else set()
    if seen & set(days):
        raise SystemExit(f"These days were used in training: {sorted(seen & set(days))}")
    arms = {"trained": (state, "final")}
    if compare:
        arms["baseline"] = (learn.new_state(), "baseline")
    results = {}
    for arm, (arm_state, folder) in arms.items():
        results[arm] = []
        for i, day in enumerate(days, 1):
            print(f"{arm} {i} ({day})...", flush=True)
            _, plays = run_day(day, arm_state, f"final-{i}", OUT / folder / f"final-{i}.json", llm)
            results[arm].append(scores(plays))
            print(f"  solved {scores(plays)}")
    summary = {arm: {"mean_outside_band": round(distance(s), 3),
                     "in_band": f"{sum(5 <= v <= 6 for x in s for v in x.values())}/{3 * len(s)}",
                     "scores": s} for arm, s in results.items()}
    write_json(OUT / "comparison.json", summary)
    print(json.dumps(summary, indent=2))


def p_value(gains):
    """Exact sign-flip test: how often would chance alone give a mean gain this large?"""
    flips = [sum(g * s for g, s in zip(gains, signs)) for signs in itertools.product((1, -1), repeat=len(gains))]
    return sum(f >= sum(gains) - 1e-9 for f in flips) / len(flips)


def run_arms(days, arms, llm):
    """Play the same days with several frozen creators. Nothing is learned here."""
    def run_arm(arm, state):
        rows = []
        for day in days:
            _, plays = run_day(day, state, f"{arm}-{day}", OUT / "evaluation" / arm / f"{day}.json", llm)
            rows.append(scores(plays))
            print(f"{arm} {day} {rows[-1]}", flush=True)
        return rows

    with ThreadPoolExecutor() as pool:
        futures = {arm: pool.submit(run_arm, arm, state) for arm, state in arms.items()}
        return {arm: future.result() for arm, future in futures.items()}


def summarise(rows):
    values = [v for row in rows for v in row.values()]
    return {"on_target": sum(5 <= v <= 6 for v in values), "of": len(values),
            "mean_outside_band": round(distance(rows), 3), "mean_solved": round(sum(values) / len(values), 2),
            "scores": rows}


def evaluate(days, llm=chat_json):
    """Frozen trained creator against the untrained one on extra days."""
    policy = json.loads((OUT / "policy.json").read_text(encoding="utf-8"))
    results = run_arms(days, {"trained": policy, "untrained": learn.new_state()}, llm)
    gains = [distance([u]) - distance([t]) for t, u in zip(results["trained"], results["untrained"])]
    summary = {"days": days, "p_value": round(p_value(gains), 4), "mean_gain": round(sum(gains) / len(gains), 3)}
    summary.update({arm: summarise(rows) for arm, rows in results.items()})
    write_json(OUT / "evaluation.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "days"}, indent=1))


def ablate(days, llm=chat_json):
    """Which half of the learning helps? Same days as evaluate, each half on its own."""
    policy = json.loads((OUT / "policy.json").read_text(encoding="utf-8"))
    results = run_arms(days, {"numbers_only": {**policy, "lessons": []},
                              "lessons_only": {**policy, "stats": {}}}, llm)
    summary = {"days": days, **{arm: summarise(rows) for arm, rows in results.items()}}
    write_json(OUT / "ablation.json", summary)
    print(json.dumps(summary, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="crossword", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "final", "all", "evaluate", "ablate", "ui"])
    parser.add_argument("--end", type=date.fromisoformat, default=date.today() - timedelta(days=1),
                        help="latest news day of the final run (default: yesterday)")
    parser.add_argument("--compare", action="store_true", help="final: also run the untrained creator")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if args.command == "ui":
        page = report.build(OUT).resolve()
        print(page)
        webbrowser.open(page.as_uri())
        return
    if args.command in ("evaluate", "ablate"):  # the 10 days before the training days
        extra = [(args.end - timedelta(days=n)).isoformat() for n in range(17, 7, -1)]
        for day in extra:
            news.fetch_day(day)
        return (evaluate if args.command == "evaluate" else ablate)(extra)
    days = [(args.end - timedelta(days=n)).isoformat() for n in range(7, -1, -1)]
    for day in days if args.command == "all" else days[:5] if args.command == "train" else days[5:]:
        news.fetch_day(day)  # a thin news day or bad key fails here, before any LLM spend
    if args.command in ("train", "all"):
        train(days[:5])
    if args.command in ("final", "all"):
        final(days[5:], args.compare or args.command == "all")


if __name__ == "__main__":
    main()
