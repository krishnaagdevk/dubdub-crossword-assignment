# News crossword engine

A creator agent turns one day of news into a 9×9, 8-word crossword. A player agent solves it as
three personas. The creator improves from the play results alone.

## Setup
1. Install [uv](https://docs.astral.sh/uv/).
2. Copy `.env.example` to `.env` and fill in:

   | Variable | Meaning |
   |---|---|
   | `LLM_BASE_URL` | Any OpenAI-compatible endpoint |
   | `LLM_API_KEY` | Key for that endpoint |
   | `LLM_MODEL` | Model name. Submitted results used `gemini-3-flash` |
   | `LLM_REASONING_EFFORT` | Optional, for models that overthink. Leave empty to match the submitted results |
   | `GUARDIAN_API_KEY` | Free key from https://open-platform.theguardian.com/access/ |

## Run
```bash
uv run python -m crossword all        # 5 training rounds, 3 final puzzles, untrained comparison
uv run python -m crossword ui         # play the puzzles and replay the personas in a browser
uv run python -m crossword evaluate   # trained against untrained creator on 10 more days
uv run python -m crossword ablate     # the same 10 days with only half of the learning
uv run python -m unittest -v          # offline tests, no keys needed
```
`train` and `final` run the two halves of `all`. The final run ends yesterday by default.
The submitted dates came from `train --end 2026-12-30` (rounds on 23–27 December) and then
`final --compare --end 2027-01-01`. LLM replies are cached in `data/llm_cache`,
so an interrupted run resumes. Delete that folder for a fresh run.

## Output
| Path | Content |
|---|---|
| `output/final/final-{1,2,3}.json` | The submitted puzzles, with every persona's play |
| `output/improvement_log.md` | One entry per round: scores and what the creator changed |
| `output/report.html` | Playable puzzles, replays and checks in one file |
| `output/comparison.json` | Final scores, and the untrained creator when that comparison finishes |
| `output/evaluation.json`, `output/ablation.json` | Written by `evaluate` and `ablate` |
| `output/glm/` | A second full run with another model, explained in WRITEUP.md |
| `output/policy.json` | What the creator has learned |

Every puzzle must pass the supplied `check_puzzle.py` before it is saved.

## How it works
```
news.py      one day of Guardian articles, cached
creator.py   propose (LLM) -> verify (code) -> edit (LLM) -> test-solve (LLM) -> lay out
grid.py      9x9 layout search, no LLM
learn.py     solve rates from play -> best grid and clues for the 5-6 target; clue lessons
player.py    three fixed personas with restricted reading; never receives an answer
report.py    builds the browser page
```
