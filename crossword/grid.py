"""Deterministic 9x9 layout: randomised greedy search with restarts. No LLM here."""
import random
from collections import Counter

SIZE, WORDS = 9, 8
ACROSS, DOWN = (0, 1), (1, 0)


def _crossings(cells, word, r, c, d):
    """Number of letters shared with the grid, or None if the placement is illegal."""
    dr, dc = d
    n = len(word)
    if r < 0 or c < 0 or r + dr * (n - 1) >= SIZE or c + dc * (n - 1) >= SIZE:
        return None
    # The squares just before and after the word must be empty.
    if (r - dr, c - dc) in cells or (r + dr * n, c + dc * n) in cells:
        return None
    crossed = 0
    for i, letter in enumerate(word):
        y, x = r + dr * i, c + dc * i
        if (y, x) in cells:
            old_letter, old_dirs = cells[y, x]
            if old_letter != letter or d in old_dirs:
                return None
            crossed += 1
        # A new letter must not touch a neighbour sideways, or it forms a junk word.
        elif (y + dc, x + dr) in cells or (y - dc, x - dr) in cells:
            return None
    return crossed if crossed < n else None


def _place(cells, word, r, c, d):
    for i, letter in enumerate(word):
        key = (r + d[0] * i, c + d[1] * i)
        cells[key] = (letter, cells.get(key, (letter, ()))[1] + (d,))


def _options(cells, word):
    """Every legal placement that crosses at least one existing word."""
    for (y, x), (letter, dirs) in cells.items():
        for i, ch in enumerate(word):
            if ch != letter:
                continue
            for d in (ACROSS, DOWN):
                if d in dirs:
                    continue
                r, c = y - d[0] * i, x - d[1] * i
                crossed = _crossings(cells, word, r, c, d)
                if crossed:
                    yield crossed, r, c, d


def _compatible(candidate, chosen):
    """One word per article, no nested answers, and no clue that gives away another answer."""
    a = candidate["answer"]
    return all(candidate["article"] != p["article"]
               and a not in p["answer"] and p["answer"] not in a
               and a not in p["clue_words"] and p["answer"] not in candidate["clue_words"]
               for p, *_ in chosen)


def _attempt(candidates, closed_target, rng):
    cells, chosen, leans, topics = {}, [], Counter(), Counter()
    target = {"closed": closed_target, "open": WORDS - closed_target}
    while len(chosen) < WORDS:
        best = None
        for cand in candidates:
            if not _compatible(cand, chosen):
                continue
            wanted = (leans[cand["lean"]] < target[cand["lean"]]) + (topics[cand["topic"]] < 2)
            if chosen:
                options = _options(cells, cand["answer"])
            else:
                # Start near the middle so later words have room on both sides.
                options = [(0, rng.randrange(2, SIZE - 2), rng.randrange(SIZE - len(cand["answer"]) + 1), ACROSS)]
            for crossed, r, c, d in options:
                key = (wanted, crossed + rng.random() * 1.5 + len(cand["answer"]) * (not chosen))
                if best is None or key > best[0]:
                    best = (key, cand, r, c, d)
        if best is None:
            return None
        _, cand, r, c, d = best
        _place(cells, cand["answer"], r, c, d)
        chosen.append((cand, r, c, d))
        leans[cand["lean"]] += 1
        topics[cand["topic"]] += 1
    return cells, chosen


def layouts(candidates, closed_target, seed=0, restarts=400, keep=40):
    """Up to `keep` legal (rows, words, crossings), best first: topic variety, target, crossings.

    ponytail: heuristic search, not an exact solver. Fine for 8 words in 81 squares.
    """
    rng = random.Random(seed)
    pool = [c for c in candidates if 3 <= len(c["answer"]) <= SIZE]
    found = {}
    for _ in range(restarts):
        rng.shuffle(pool)
        # Jitter the target so the learner has different mixes to choose from.
        target = min(WORDS, max(0, closed_target + rng.choice((-1, 0, 0, 1))))
        result = _attempt(pool, target, rng)
        if not result:
            continue
        cells, chosen = result
        rows = ["".join(cells.get((r, c), ("#",))[0] for c in range(SIZE)) for r in range(SIZE)]
        crossings = sum(len(dirs) == 2 for _, dirs in cells.values())
        topics = Counter(p[0]["topic"] for p in chosen)
        variety = sum(min(2, n) for n in topics.values())
        off = abs(sum(p[0]["lean"] == "closed" for p in chosen) - closed_target)
        found["/".join(rows)] = ((variety, -off, crossings), rows, chosen, crossings)
    best = sorted(found.values(), key=lambda x: x[0], reverse=True)[:keep]
    # Variety is a hard preference: never trade topic balance for a better score.
    return [(rows, _number(chosen), crossings) for key, rows, chosen, crossings in best if key[0] == best[0][0][0]]


def _number(chosen):
    """Standard crossword numbering, left to right then top to bottom."""
    starts = sorted({(r, c) for _, r, c, _ in chosen})
    number = {pos: i + 1 for i, pos in enumerate(starts)}
    words = [{**cand, "id": f"{number[r, c]}{'A' if d == ACROSS else 'D'}",
              "direction": "across" if d == ACROSS else "down", "row": r + 1, "col": c + 1}
             for cand, r, c, d in chosen]
    return sorted(words, key=lambda w: (number[w["row"] - 1, w["col"] - 1], w["id"]))
