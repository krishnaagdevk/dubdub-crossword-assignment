"""How the creator improves: a solve-probability model plus written clue lessons.

1. Before the puzzle is built the creator test-solves its own clues from headlines alone.
   A clue it gets is "open" (anyone may solve it), one it misses is "closed" (needs the article).
   Every play then tells us how often personas solve open and closed clues, on their own topic
   and on others.
2. Those counts give smoothed solve probabilities (Beta-Binomial).
3. For the next puzzle we score real layouts, with either of two clues per word, and keep
   the one most likely to leave all three personas on 5 or 6 solves.
4. An LLM reads the play traces and rewrites a short list of clue-writing lessons.
"""
import itertools
import json
import math

from .grid import WORDS

TOPICS = ("sports", "entertainment", "current_affairs")
STYLES = ("direct", "oblique")
PERSONA_TOPIC = {"sports_fan": "sports", "entertainment_fan": "entertainment",
                 "current_affairs_fan": "current_affairs"}
# Starting guesses made before any play. Data overrides them.
PRIOR = {"own/open": 0.9, "own/closed": 0.7, "other/open": 0.7, "other/closed": 0.3}
STRENGTH = 4  # how many observations a prior is worth
DECAY = 0.8   # older rounds count less, because the lessons change how clues are written


def new_state():
    return {"stats": {}, "lessons": []}


def _kind(persona, topic, access):
    return f"{'own' if PERSONA_TOPIC[persona] == topic else 'other'}/{access}"


def pooled(state, kind):
    """Solve rate of a kind of word over all personas, shrunk toward the prior."""
    rows = [state["stats"].get(f"{p}/{kind}", [0, 0]) for p in PERSONA_TOPIC]
    return (sum(s for s, _ in rows) + STRENGTH * PRIOR[kind]) / (sum(n for _, n in rows) + STRENGTH)


def probability(state, persona, topic, access):
    """One persona's solve rate, shrunk toward the pooled rate."""
    kind = _kind(persona, topic, access)
    s, n = state["stats"].get(f"{persona}/{kind}", [0, 0])
    return (s + STRENGTH * pooled(state, kind)) / (n + STRENGTH)


def chance_in_band(probs, low=5, high=6):
    """P(low <= solved <= high) for independent words (Poisson binomial)."""
    dist = [1.0]
    for p in probs:
        dist = [a * (1 - p) + b * p for a, b in zip(dist + [0.0], [0.0] + dist)]
    return sum(dist[low:high + 1])


def score(state, kinds):
    """Log chance that all three personas land in the band. kinds: [(topic, access)]."""
    return sum(math.log(chance_in_band([probability(state, p, *k) for k in kinds]) + 1e-9)
               for p in PERSONA_TOPIC)


def balanced(closed):
    """Word kinds of a topic-balanced puzzle with this many closed clues."""
    return [(TOPICS[i % 3], "closed" if i < closed else "open") for i in range(WORDS)]


def ideal_mix(state):
    """How many of the 8 clues should be closed."""
    return max(range(WORDS + 1), key=lambda closed: score(state, balanced(closed)))


def choose(state, layouts):
    """Pick the layout and the clue for each word with the best chance of hitting the band."""
    best = None
    for rows, words, crossings in layouts:
        table = [[{s: probability(state, p, w["topic"], w["access"][s]) for s in STYLES} for w in words]
                 for p in PERSONA_TOPIC]
        # Enjoyment: livelier entries and denser grids win when difficulty is about equal.
        taste = 0.03 * crossings + 0.02 * sum(w["quality"] for w in words)
        for styles in itertools.product(STYLES, repeat=len(words)):
            value = sum(math.log(chance_in_band([t[s] for t, s in zip(row, styles)]) + 1e-9) for row in table)
            value += taste
            if best is None or value > best[0]:
                best = (value, rows, words, styles)
    _, rows, words, styles = best
    return rows, [{**w, "style": s, "clue": w["clues"][s], "access": w["access"][s]} for w, s in zip(words, styles)]


def record(state, words, plays):
    """Add one round of observations. Words never reached after giving up count as unsolved."""
    for stat in state["stats"].values():
        stat[:] = [x * DECAY for x in stat]
    for play in plays:
        solved = solved_ids(words, play)
        for w in words:
            key = f"{play['persona']}/{_kind(play['persona'], w['topic'], w['access'])}"
            stat = state["stats"].setdefault(key, [0, 0])
            stat[0] += w["id"] in solved
            stat[1] += 1


def solved_ids(words, play):
    answers = {w["id"]: w["answer"] for w in words}
    return {a["word"] for a in play["attempts"] if a["guess"] == answers[a["word"]]}


REFLECT = """You are the clue-writing coach of a news crossword creator.
Goal: each of three players solves exactly 5 or 6 of 8 words. Each player read full articles
for one topic and only headlines for the rest. An "open" clue was solvable from headlines alone,
a "closed" one needs the article. Code already adjusts how many of each are used, so your job is
craft: how to write clues that are precise, fair and fun, and how to choose answers.
You get, per word: the clue, who solved it and the wrong guesses, and a verdict per player.
- If players found it too easy: make clues depend on one specific, checkable story detail
  (who, what, where), and choose answers that are not ordinary words anyone could guess.
- If too hard: add a concrete detail that a reader would recognise.
- Never advise vagueness, ambiguity or obscurity. A wrong guess that also fits the clue means the
  clue was unfair.
Return the full lesson list: copy lessons that still hold word for word, add new ones, drop what the evidence contradicts. At most 5
short general rules, each something a clue writer can act on. Never mention specific people,
places or stories, because the next puzzle uses a different day.
Reply as JSON: {"lessons": ["..."], "diagnosis": "one sentence on what went wrong or right"}"""


def verdict(solved):
    return "too hard" if solved < 5 else "too easy" if solved > 6 else "on target"


def reflect(state, words, plays, llm):
    trace = []
    for w in words:
        guesses = [(p["persona"], a["guess"]) for p in plays for a in p["attempts"] if a["word"] == w["id"]]
        trace.append({"clue": w["clue"], "answer": w["answer"], "topic": w["topic"], "answer_in": w["tier"], "style": w["style"], "access": w["access"],
                      "solved_by": [p for p, g in guesses if g == w["answer"]],
                      "wrong_guesses": [g for _, g in guesses if g and g != w["answer"]],
                      "no_idea": [p for p, g in guesses if not g]})
    result = llm(REFLECT, json.dumps({"current_lessons": state["lessons"],
                                      "verdict": {p["persona"]: f"{p['words_solved']}/8, " + verdict(p["words_solved"]) for p in plays},
                                      "words": trace}))
    state["lessons"] = [str(x) for x in result.get("lessons", [])][:5]
    return str(result.get("diagnosis", ""))
