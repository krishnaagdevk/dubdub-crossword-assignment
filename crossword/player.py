"""Player agent. Fixed prompt, no memory between puzzles, never receives an answer.

It sees what a person would: the articles its persona reads, the clues, word lengths and
the letters filled in by words it has already solved.
"""
import hashlib
import json
import os

from .creator import letters

PERSONAS = {
    "sports_fan": ("sports", 3),
    "entertainment_fan": ("entertainment", 4),
    "current_affairs_fan": ("current_affairs", 6),
}

PROMPT = """You are a casual news reader solving a crossword about today's news.
You know only what is written under YOUR READING: some full articles, and only the headlines
of everything else. Do not use outside knowledge of today's events.
Each turn, pick the ONE remaining clue you are most confident about and guess it.
The pattern shows known letters; _ is unknown. If you honestly have no idea for any clue,
pick one and give an empty guess. Do not invent an answer you cannot justify.
Reply as JSON: {"word": "<id>", "guess": "<ONE WORD or empty>"}"""


def reading(articles, topic):
    return "\n\n".join(f"{a['title']}\n{a['body']}" if a["topic"] == topic else f"{a['title']} (headline only)"
                       for a in articles)


def _squares(word):
    down = word["direction"] == "down"
    return [(word["row"] + i * down, word["col"] + i * (not down)) for i in range(len(word["answer"]))]


def fingerprint():
    """Logged every round as evidence that the player never changes."""
    return hashlib.sha256(json.dumps([PROMPT, PERSONAS, os.getenv("LLM_MODEL")]
                                     + [e for e in [os.getenv("LLM_REASONING_EFFORT")] if e]).encode()).hexdigest()[:12]


def _fits(guess, pattern):
    return len(guess) == len(pattern) and all(p in ("_", g) for g, p in zip(guess, pattern))


def _turn(text, board, llm):
    """One guess. Like a person with a pen, it may rethink once if the word does not fit."""
    ask = f"YOUR READING\n{text}\n\nREMAINING CLUES\n{json.dumps(board)}"
    patterns = {b["id"]: b["pattern"].split() for b in board}
    wid = guess = note = ""
    for _ in range(2):
        reply = llm(PROMPT, ask + note)
        wid, guess = str(reply.get("word", "")), letters(str(reply.get("guess") or ""))
        if wid in patterns and (not guess or _fits(guess, patterns[wid])):
            return wid, guess
        note = (f"\n\n{guess or 'That'} does not fit {wid or 'any clue'}. Check the id, length and pattern, "
                "then try again or leave the guess empty.")
    return (wid, guess) if wid in patterns else (board[0]["id"], "")


def play(persona, articles, words, llm):
    topic, limit = PERSONAS[persona]
    text = reading(articles, topic)
    remaining = {w["id"]: w for w in words}
    filled, attempts, streak, solved = {}, [], 0, 0
    while remaining and streak < limit:
        # Only clue, length and pattern leave this function. Never the answer.
        board = [{"id": w["id"], "clue": w["clue"], "length": len(w["answer"]),
                  "pattern": " ".join(filled.get(s, "_") for s in _squares(w))} for w in remaining.values()]
        wid, guess = _turn(text, board, llm)
        word = remaining.pop(wid)
        attempts.append({"word": wid, "guess": guess})
        if guess == word["answer"]:  # the grid checks the entry, as a crossword app would
            solved += 1
            streak = 0
            filled.update(zip(_squares(word), word["answer"]))
        else:
            streak += 1
    return {"persona": persona, "attempts": attempts, "gave_up": streak >= limit, "words_solved": solved}
