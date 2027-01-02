"""python -m unittest -v   (no network, no API key: a fake LLM stands in)"""
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import openai

import crossword.__main__ as app
from check_puzzle import check
from crossword import creator, grid, learn, llm, player
from crossword.llm import parse_json

WORDS = """TRAILER WICKET ALBUM BUDGET MEDAL MERGER ACTOR SINGER STADIUM CINEMA SENATE STRIKER
TENNIS GUITAR MARKET ELECTION TARIFF BOWLER CONCERT PREMIER RECORD COACH DRAMA ROBOT""".split()


def fake_articles():
    topics = list(learn.TOPICS)
    return [{"id": i, "topic": topics[i % 3], "title": f"Story about {w}" if i % 2 else f"Story number {i}",
             "body": f"Today the word {w.title()} appeared.", "url": f"https://x/{i}",
             "published_date": "2026-01-01"} for i, w in enumerate(WORDS)]


def fake_llm(system, user, temperature=0.0):
    if system.startswith(creator.PROPOSE):
        return {"entries": [{"answer": w, "direct": f"Clue {i}", "oblique": f"Hint {i}", "article": i} for i, w in enumerate(WORDS)]}
    if system == creator.EDIT:
        return {"scores": {str(i): 4 for i in range(40)}}
    if system == creator.SOLVE:
        return {"answers": {}}
    if system == player.PROMPT:
        board = json.loads(user.rsplit("REMAINING CLUES\n", 1)[1])
        answer = WORDS[int(board[0]["clue"].split()[1])]
        read = user.split("REMAINING CLUES")[0].upper()
        return {"word": board[0]["id"], "guess": answer if answer in read else ""}
    return {"lessons": ["Be concrete."], "diagnosis": "ok"}


class GridTest(unittest.TestCase):
    def test_many_random_grids_pass_the_official_checker(self):
        for seed in range(10):
            pool = random.Random(seed).sample(WORDS, 20)
            cands = [{"answer": w, "article": i, "topic": learn.TOPICS[i % 3], "lean": "closed", "clue": "c",
                      "clue_words": set(),
                      "source": {"title": "t", "url": "http://x", "published_date": "2026-01-01"}}
                     for i, w in enumerate(pool)]
            options = grid.layouts(cands, 0, seed=seed)
            self.assertTrue(options, f"seed {seed}")
            plays = [{"persona": p, "attempts": [], "gave_up": False, "words_solved": 0} for p in player.PERSONAS]
            for rows, words, _ in options:
                puzzle = {"puzzle_id": "x", "news_date": "2026-01-01", "grid": rows, "words": words, "plays": plays}
                self.assertEqual(check(puzzle), [], f"seed {seed}")


class CreatorTest(unittest.TestCase):
    def test_only_grounded_clean_entries_survive(self):
        articles = [{"id": 0, "topic": "sports", "title": "Mbappé scores", "body": "A penalty won it.",
                     "url": "http://x", "published_date": "2026-01-01"}]
        def entry(answer, direct, article=0, oblique="Fine clue"):
            return {"answer": answer, "direct": direct, "oblique": oblique, "article": article}

        entries = [entry("Mbappé", "Forward on target"), entry("PENALTY", "Spot kick"),
                   entry("CRICKET", "Not in the news"), entry("WON", "It was won"),
                   entry("SCORES", "Nets", article=9), entry("SCORES", "Nets", oblique="A score, repeated"),
                   "garbage", {"answer": "WON"}]
        good = creator.validate(entries, articles)
        self.assertEqual([(e["answer"], e["tier"]) for e in good], [("MBAPPE", "headline"), ("PENALTY", "body")])

    def test_rejected_entries_never_return(self):
        def llm(system, user, temperature=0.0):
            return {"scores": {str(i): 1 if i in (0, 4) else 4 for i in range(8)}} if system == creator.EDIT else fake_llm(system, user)

        _, words = creator.create(fake_articles(), learn.new_state(), llm)
        self.assertFalse({w["answer"] for w in words} & {WORDS[i] for i in (0, 1, 2, 12, 13, 14)})


class PlayerTest(unittest.TestCase):
    def test_gives_up_at_limit_and_never_sees_answers(self):
        seen = []

        def blank(system, user, temperature=0.0):
            seen.append(user)
            return {"word": "nope"}

        words = [{"id": f"{i}A", "answer": "ZEBRA", "clue": "c", "row": i, "col": 1, "direction": "across"}
                 for i in range(1, 9)]
        for persona, (_, limit) in player.PERSONAS.items():
            result = player.play(persona, fake_articles(), words, blank)
            self.assertEqual((len(result["attempts"]), result["gave_up"]), (limit, True))
        self.assertNotIn("ZEBRA", "".join(seen))

    def test_headline_only_outside_own_topic(self):
        text = player.reading(fake_articles(), "sports")
        self.assertIn("Trailer appeared", text)      # article 0 is sports: full body
        self.assertNotIn("Wicket appeared", text)    # article 1 is entertainment: headline only


def simulate(truth, rounds, rng):
    """Synthetic players with known solve rates: trained vs untrained chance of hitting the band."""
    def words_for(state):
        return [{"id": str(i), "answer": "A", "topic": t, "access": a}
                for i, (t, a) in enumerate(learn.balanced(learn.ideal_mix(state)))]

    def rate(persona, w):
        return truth[learn._kind(persona, w["topic"], w["access"])]

    def true_chance(state):
        words = words_for(state)
        return sum(learn.chance_in_band([rate(p, w) for w in words]) for p in learn.PERSONA_TOPIC) / 3

    state = learn.new_state()
    before = true_chance(state)
    for _ in range(rounds):
        words = words_for(state)
        learn.record(state, words, [{"persona": p, "attempts": [
            {"word": w["id"], "guess": "A" if rng.random() < rate(p, w) else ""} for w in words]}
            for p in learn.PERSONA_TOPIC])
    return before, true_chance(state)


class LearnTest(unittest.TestCase):
    def test_p_value(self):
        self.assertEqual(app.p_value([1, 1, 1]), 1 / 8)
        self.assertEqual(app.p_value([0, 0]), 1)

    def test_poisson_binomial(self):
        self.assertAlmostEqual(learn.chance_in_band([0.5] * 8), (56 + 28) / 256)

    def test_learning_helps_when_players_differ_from_the_prior(self):
        for name, shift in (("stronger", 0.25), ("weaker", -0.2)):
            truth = {k: min(0.98, max(0.02, v + shift)) for k, v in learn.PRIOR.items()}
            runs = [simulate(truth, 5, random.Random(seed)) for seed in range(20)]
            before, after = (sum(x) / len(runs) for x in zip(*runs))
            print(f"  {name} players: chance in band {before:.2f} -> {after:.2f}")
            self.assertGreater(after, before)


class EndToEndTest(unittest.TestCase):
    def test_parse_json_with_noise(self):
        self.assertEqual(parse_json('<think>{x}</think>```json\n{"a": 1}\n```'), {"a": 1})

    def test_llm_cuts_off_endless_thinking(self):
        chunk = mock.Mock(choices=[mock.Mock(delta=mock.Mock(content="{}"))])
        stream = mock.MagicMock()
        stream.__iter__.side_effect = lambda: iter([chunk, chunk])
        with mock.patch.dict(os.environ, {"LLM_MODEL": "m", "LLM_REASONING_EFFORT": "low"}), \
                mock.patch.object(llm, "_client") as client, \
                mock.patch.object(llm.time, "monotonic", side_effect=[0, 1, 2, 0, 1, 91]):
            client.return_value.chat.completions.create.return_value = stream
            self.assertEqual(llm._complete([], 0.0), "{}{}")
            with self.assertRaises(ValueError):
                llm._complete([], 0.0)

    def test_llm_recovers_from_a_blip_and_bad_json(self):
        blip = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
        env = {"LLM_BASE_URL": "http://x", "LLM_API_KEY": "k", "LLM_MODEL": "m"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(llm, "CACHE", Path(tmp)), \
                mock.patch.dict(os.environ, env), mock.patch.object(llm.time, "sleep"), \
                mock.patch.object(llm, "_complete", side_effect=[blip, "sorry", '{"a": 1}']) as complete:
            self.assertEqual(llm.chat_json("s", "u"), {"a": 1})
            self.assertEqual(llm.chat_json("s", "u"), {"a": 1})  # second call comes from the cache
            self.assertEqual([c.args[1] for c in complete.call_args_list], [0.0, 0.0, 0.7])
            self.assertEqual(complete.call_count, 3)

    def test_train_then_final(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(app, "OUT", Path(tmp)), \
                mock.patch.object(app.news, "fetch_day",
                                  lambda day: [{**a, "published_date": day} for a in fake_articles()]):
            app.train([f"2026-01-0{i}" for i in range(1, 6)], llm=fake_llm)
            app.final(["2026-01-06", "2026-01-07", "2026-01-08"], True, llm=fake_llm)
            self.assertEqual(len(json.loads((Path(tmp) / "improvement_log.json").read_text())), 5)
            for i in (1, 2, 3):
                puzzle = json.loads((Path(tmp) / "final" / f"final-{i}.json").read_text())
                self.assertEqual(check(puzzle), [])
            app.evaluate(["2025-12-01", "2025-12-02"], llm=fake_llm)
            self.assertEqual(json.loads((Path(tmp) / "evaluation.json").read_text())["trained"]["of"], 6)
            app.ablate(["2025-12-01", "2025-12-02"], llm=fake_llm)
            self.assertEqual(json.loads((Path(tmp) / "ablation.json").read_text())["lessons_only"]["of"], 6)
            with self.assertRaises(SystemExit):  # training days may not be reused
                app.final(["2026-01-01"], False, llm=fake_llm)


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)
    unittest.main()
