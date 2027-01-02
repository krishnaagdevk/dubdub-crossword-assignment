# Prompt pack: news crossword engine

**Origin.** This is a cleaned-up build guide, written after the project was finished and with
Claude's help. It is not a transcript of the original chat. The project was built with Claude Code
in many short messages; this pack puts the final design into prompts that can be reused.

Part A lists the prompts the system itself uses. Part B lists prompts for building it again.

## Part A: prompts inside the system

| Prompt | File | Job |
|---|---|---|
| `PROPOSE` | `crossword/creator.py` | Suggest answers from the news, each with a direct and an oblique clue |
| `EDIT` | `crossword/creator.py` | Score each entry from 0 to 5; low scores are dropped |
| `SOLVE` | `crossword/creator.py` | Test-solve clues from headlines only, to label them open or closed |
| `PROMPT` | `crossword/player.py` | Play one turn as a persona. Never changes between rounds |
| `REFLECT` | `crossword/learn.py` | Read the plays and keep up to 5 clue-writing lessons |

Only the proposing step uses temperature 0.7, for variety. The rest use 0.

## Part B: prompts to build it

Give these in order, and check each step before moving on. Attach the assignment PDF,
`sample_puzzle.json` and `check_puzzle.py` to the first one.

### 1. Understand and plan
> Read the assignment PDF, the sample puzzle and the checker. Do not write code yet.
> List every hard requirement, and say which the checker enforces and which it does not. Then
> propose the smallest design that meets them all. For each part, say whether an LLM or plain code
> should do it, and why.

**Check:** the plan covers 9x9, exactly 8 connected words, three personas, one command for 5 rounds,
and 3 unseen final days including the day before submission.

### 2. Settings and model client
> Use Python and uv. Write a small client for any OpenAI-compatible endpoint. Read the base URL,
> API key and model name from `.env`, and never print the key. Ask for JSON, and retry when the
> reply is not valid JSON or the connection drops. Cache replies on disk so an interrupted run
> resumes. Give a clear message when a setting is missing.

**Check:** run it with no `.env`. It should name the missing setting.

### 3. News
> Fetch one day of articles from the Guardian API, 10 each for sports, entertainment and current
> affairs, with title, URL, date and body text. Skip quizzes, letters, briefings and obituaries.
> Cache each day.

**Check:** every article's date matches the requested day.

### 4. Creator: answers and clues
> For each topic, ask the model for single-word answers taken from the articles. Each answer needs
> two clues: one direct, one oblique. Then verify in code, not with the model, that the answer
> appears in its cited article and that neither clue contains the answer or a form of it. Finally,
> have the model score each entry as a strict editor, and drop the dull ones.

**Check:** feed it an invented answer and a leaking clue. Both must be rejected.

### 5. Grid
> Write a 9x9 layout search in plain code, with no LLM. Place exactly 8 connected words, use
> standard numbering, and never create accidental words. Use a randomised greedy search with
> restarts and a fixed seed, and return several different layouts.

**Check:** every layout passes `check_puzzle.py`.

### 6. Player
> Build one player with three fixed personas. Each reads full articles on its own topic and only
> headlines elsewhere. It guesses one clue per turn, sees letters from solved crossings, and stops
> after 3, 4 or 6 misses in a row. It must never receive an answer, keep no memory between
> puzzles, and never change. Log a fingerprint of its prompt and settings every round.

**Check:** a test confirms that no answer appears in anything sent to the player.

### 7. Learning
> The creator must improve using only the play results. Before play, have it test-solve its own
> clues from headlines alone: solved clues are "open", the others "closed". From the plays, estimate
> how often open and closed clues are solved on a reader's own topic and on other topics. Smooth the
> estimates, because there is little data, and let older rounds count less. Then choose the layout
> and clues with the highest chance of leaving all three personas on 5 or 6. Also keep up to 5
> written lessons, and never let them recommend vague clues.

**Check:** with simulated players, the chance of hitting the target rises over the rounds.

### 8. One command and a log
> Add one command that runs 5 training rounds on different days, then 3 final puzzles on later,
> unseen days ending yesterday. Nothing may need editing between rounds. Have the code write an
> improvement log with one entry per round: words solved by each persona, and what changed. Refuse
> to save a puzzle that fails `check_puzzle.py`.

**Check:** run it from start to finish in a clean copy of the project.

### 9. Prove the improvement
> Compare the trained creator with an untrained one on the same days with the same player. Report
> scores on target and the mean distance from 5 or 6. Repeat on 10 other unseen days and calculate
> an exact sign-flip p-value. Report weak results too. Do not tune anything on these days.

**Check:** recalculate the totals from the raw puzzle files.

### 10. Page and write-up
> Build one self-contained HTML page where I can play each puzzle, replay each persona's guesses,
> and see the scores and learning log. It must work with a keyboard and on a phone. Then draft one
> page covering key choices, rejected options, what the creator learned, whether it improved, and
> how the player differs from a real person. Use only numbers found in the output files.

**Check:** compare every number in the write-up with the output files.

## What changed along the way

- The first difficulty signal was whether an answer appeared in a headline or only in the body.
  It put 5 of 15 training scores on target, because common words are guessable wherever they
  appear. Step 7 describes the replacement.
- The first coaching prompt drifted towards vague clues. The current one forbids that.
- The first model returned empty replies to large requests, so step 4 works one topic at a time.
