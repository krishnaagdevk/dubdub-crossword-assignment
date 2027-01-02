"""Builds output/report.html: play the puzzles, replay the personas, check every claim.

One self-contained file with the data embedded, so it opens by double-click with no server.
"""
import json
from pathlib import Path

from check_puzzle import check

from . import creator


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def puzzle_checks(puzzle, news_dir=Path("data/news")):
    """Re-verify a saved puzzle from scratch. Each item: [label, passed, detail]."""
    errors = check(puzzle)
    words = puzzle["words"]
    leaks = [w["answer"] for w in words if creator.leaks(w["answer"], w["clue"])]
    checks = [["Passes check_puzzle.py", not errors, "; ".join(errors)],
              ["No clue contains its answer", not leaks, ", ".join(leaks)]]
    articles = _load(news_dir / f"{puzzle['news_date']}.json")
    if articles:
        by_url = {a["url"]: creator.tokens(a["title"] + " " + a["body"]) for a in articles}
        missing = [w["answer"] for w in words if w["answer"] not in by_url.get(w["source"]["url"], ())]
        checks.append(["Every answer appears in its article", not missing, ", ".join(missing)])
    outside = [f"{p['persona'].replace('_', ' ')} solved {p['words_solved']}" for p in puzzle["plays"]
               if not 5 <= p["words_solved"] <= 6]
    checks.append(["All three readers solved 5 or 6", not outside, ", ".join(outside)])
    return checks


def build(out):
    puzzles = []
    for folder, label in (("final", "Final"), ("rounds", "Round"), ("baseline", "Untrained")):
        for i, path in enumerate(sorted((out / folder).glob("*.json")), 1):
            puzzle = _load(path)
            puzzles.append({"group": folder, "label": f"{label} {i}", "puzzle": puzzle,
                            "checks": puzzle_checks(puzzle)})
    if not puzzles:
        raise SystemExit("No puzzles yet. Run `python -m crossword all` first.")
    data = {"puzzles": puzzles, "log": _load(out / "improvement_log.json") or [],
            "evaluation": _load(out / "evaluation.json"), "ablation": _load(out / "ablation.json")}
    # "<" is escaped so that news text can never close the script tag.
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    page = out / "report.html"
    page.write_text(template.replace("__DATA__", blob), encoding="utf-8")
    return page
