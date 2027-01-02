"""Creator agent: LLM proposes and edits words, code verifies them, search lays them out."""
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

from . import grid, learn

PROPOSE = """You set a daily news crossword that people enjoy solving over coffee.
From the articles, propose up to 14 entries.
- answer: ONE word, 3 to 9 letters, written in that article exactly in that form. Prefer vivid,
  familiar words, places and well known surnames. Avoid filler such as SAID, YEAR or PEOPLE and
  names that only specialists know. Vary the lengths and include several of 3 to 5 letters.
- About half the answers should appear in an article headline, half only in a body.
- article: the id of the article the fact comes from. At most 2 entries per article.
- Every entry gets two clues for the same answer, each under 90 characters, each true according
  to the article, each with one fair answer and matching its part of speech and number:
  - direct: says plainly what it is or did in the story.
  - oblique: hints at the same story with less detail or light wordplay. Harder, still fair.
- A clue must make sense to someone who has not seen the article. Never include the answer, a
  form of it, or a headline with a blank. Avoid making light of deaths and tragedies.
Reply as JSON: {"entries": [{"answer": "...", "direct": "...", "oblique": "...", "article": 0}]}"""

EDIT = """You are a demanding crossword editor. You get articles, then numbered entries.
Score every entry from 0 to 5 for how much a solver would enjoy it.
0: a clue says something its article does not support, fits several common answers of that
   length, gives the answer away, or makes light of a tragedy.
1-2: dull or trivial. The answer is an incidental word, or the clue is about nothing the story is
   really about.
3: fair and clear. 4-5: a lively answer central to the story, with a clue that makes you smile
   or want to read the article.
Reply as JSON: {"scores": {"<entry number>": <score>}}"""

SOLVE = """Solve these crossword clues. All you know of today's news is these headlines, plus
general knowledge. The number is the answer's length. Leave a clue out if you have no idea.
Reply as JSON: {"answers": {"<clue number>": "<ONE WORD>"}}"""

PER_TOPIC, TRIES = 9, 3


def letters(text):
    """ASCII uppercase letters only (Mbappé -> MBAPPE)."""
    return re.sub(r"[^A-Z]", "", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().upper())


def tokens(text):
    return {letters(t) for t in re.findall(r"[^\W\d_]+", text)}


def leaks(answer, clue):
    """True if the clue contains the answer, or a word of 4+ letters that sits inside the answer."""
    joined = {letters(clue), re.sub(r"[^a-z]", "", clue.lower()).upper()}  # second form: check_puzzle's rule
    return any(answer in j for j in joined) or any(len(t) >= 4 and t in answer for t in tokens(clue))


def validate(entries, articles):
    """Keep only entries that are provably from that day's news. Code decides tier, not the LLM."""
    headline_words = set().union(*(tokens(a["title"]) for a in articles))
    by_id = {a["id"]: a for a in articles}
    good, seen = [], set()
    for e in entries if isinstance(entries, list) else []:
        try:
            answer, article = letters(str(e["answer"])), by_id[int(e["article"])]
            clues = {s: str(e[s]).strip() for s in learn.STYLES}
        except (KeyError, TypeError, ValueError):
            continue
        if not 3 <= len(answer) <= grid.SIZE or answer in seen:
            continue
        if any(not c or leaks(answer, c) for c in clues.values()):
            continue
        if answer not in tokens(article["title"] + " " + article["body"]):
            continue
        seen.add(answer)
        good.append({"answer": answer, "clues": clues, "clue_words": tokens(" ".join(clues.values())),
                     "article": article["id"], "topic": article["topic"],
                     "tier": "headline" if answer in headline_words else "body",
                     "source": {k: article[k] for k in ("title", "url", "published_date")}})
    return good


def _packet(articles):
    return "\n\n".join(f"[{a['id']}] ({a['topic']}) {a['title']}\n{a['body']}" for a in articles)


def _propose(own, articles, lessons, used, llm):
    system = PROPOSE
    if lessons:
        system += "\nLessons from earlier rounds, follow them:" + "".join(f"\n- {x}" for x in lessons)
    user = _packet(own)
    if used:
        user += "\n\nAlready proposed, choose different answers: " + ", ".join(sorted(used))
    return validate(llm(system, user, temperature=0.7).get("entries"), articles)


def _edit(candidates, articles, llm):
    listing = "\n".join(f"{i}. {c['answer']} (article {c['article']}) direct: {c['clues']['direct']} | "
                        f"oblique: {c['clues']['oblique']}" for i, c in enumerate(candidates))
    scores = llm(EDIT, f"{_packet(articles)}\n\nENTRIES\n{listing}").get("scores")
    scores = scores if isinstance(scores, dict) else {}
    kept = []
    for i, c in enumerate(candidates):
        try:
            quality = float(scores[str(i)])
        except (KeyError, TypeError, ValueError):
            continue  # an entry the editor did not judge is not good enough to print
        if quality >= 3:
            kept.append({**c, "quality": quality})
    return kept


def _topic_pool(topic, articles, lessons, llm):
    """Verified entries for one topic. Small requests are faster and models follow them better."""
    own = [a for a in articles if a["topic"] == topic]
    pool, used = [], set()
    for _ in range(TRIES):
        fresh = [c for c in _propose(own, articles, lessons, used, llm)
                 if c["topic"] == topic and c["answer"] not in used]
        used |= {c["answer"] for c in fresh}
        if fresh:
            pool += _edit(fresh, own, llm)  # a rejected entry never comes back
        if len(pool) >= PER_TOPIC:
            break
    return pool


def _test_solve(pool, articles, llm):
    """Mark each clue open or closed. This is the creator proof-reading itself, not the player."""
    headlines = "\n".join(a["title"] for a in articles)

    def solve(style):
        clues = "\n".join(f"{i}. {c['clues'][style]} ({len(c['answer'])})" for i, c in enumerate(pool))
        answers = llm(SOLVE, f"HEADLINES\n{headlines}\n\nCLUES\n{clues}").get("answers")
        return answers if isinstance(answers, dict) else {}

    # One call per style, so an easy clue cannot help with its harder twin.
    with ThreadPoolExecutor() as executor:
        solved = dict(zip(learn.STYLES, executor.map(solve, learn.STYLES)))
    marked = []
    for i, c in enumerate(pool):
        access = {s: "open" if letters(str(solved[s].get(str(i), ""))) == c["answer"] else "closed"
                  for s in learn.STYLES}
        marked.append({**c, "access": access, "lean": "closed" if "closed" in access.values() else "open"})
    return marked


def create(articles, state, llm, seed=0):
    """Returns (grid_rows, words)."""
    with ThreadPoolExecutor() as executor:
        pools = executor.map(lambda t: _topic_pool(t, articles, state["lessons"], llm), learn.TOPICS)
        pool = list({c["answer"]: c for topic_pool in pools for c in topic_pool}.values())
    pool = _test_solve(pool, articles, llm)
    options = grid.layouts(pool, learn.ideal_mix(state), seed=seed)
    if not options:
        raise SystemExit(f"Could not build a grid from {len(pool)} verified entries. Try a stronger LLM_MODEL.")
    return learn.choose(state, options)
