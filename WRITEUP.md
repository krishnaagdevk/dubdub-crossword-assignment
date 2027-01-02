# News crossword engine: one page

## Key choices
- **The LLM handles language; code handles rules.** The model proposes, edits and test-solves clues. Code checks that every answer appears in its cited article, that no clue leaks an answer, and builds the grid. An invented answer cannot reach a puzzle.
- **The creator test-solves its own clues.** It tries each clue using only the headlines. Clues it solves are "open"; clues it misses are "closed" and need the article. Each word has two clues, so difficulty can be tuned without changing the word.
- **Learning is a small, readable model.** From how the personas play, it estimates four solve rates: open or closed, on the reader's own topic or another (Beta-Binomial smoothing, older rounds count less). It then picks the grid and clues most likely to leave all three personas on 5 or 6 (Poisson-binomial). An LLM coach also keeps up to 5 clue-writing lessons.
- **Tools.** Python, `gemini-3-flash` through an OpenAI-compatible API, the Guardian API for dated full articles, and a randomised greedy grid search.

## What I rejected
- **Prompt rewriting as the only way to learn.** My first version coached itself into vaguer clues, not better ones.
- **Headline or body as the difficulty signal.** Words like SALES are guessable wherever they appear. With it, 5 of 15 training scores were on target; with self test-solving, 8 of 15 in development and 7 of 15 in the submitted run.
- **LLM-drawn grids, agent frameworks and fine-tuning.** Unreliable, unnecessary, and far too little data.

## What the creator learned
Open clues are solved by almost everyone (98% on own topic, 93% on others). Closed clues are solved by 88% of topic readers but only 28% of other readers; it had started by guessing 70% and 30%. It moved from 6 open and 2 closed clues to about 4 and 4, and learned to prefer names and distinctive terms to ordinary words.

## Did it improve?
**Yes.** The submitted finals put 8 of 9 scores on target, against 3 of 9 for the untrained creator on the same days. The average miss is how many words a score falls outside 5–6.

| Sports, entertainment, current affairs | 30 Dec | 31 Dec | 1 Jan | On target | Average miss |
|---|---|---|---|---|---|
| Trained | 6, 6, 6 | 6, 5, 5 | 6, 5, 7 | **8 of 9** | **0.11** |
| Untrained | 7, 8, 6 | 6, 6, 8 | 7, 8, 7 | 3 of 9 | 1.00 |

Three days are few, so I also tested 10 other unseen days, and each half of the learning on its own.

| Creator, 10 unseen days | On target | Average miss |
|---|---|---|
| Trained | **19 of 30** | **0.37** |
| Solve rates only | 14 of 30 | 0.70 |
| Lessons only | 7 of 30 | 1.10 |
| Untrained | 6 of 30 | 1.23 |

Trained beats untrained (exact sign-flip test, p = 0.004). The solve rates do most of the work; the extra gain from adding lessons is borderline (p = 0.05). 19 of 30 is the fairer guide to what to expect. Training was uneven: round 2 was too hard (3, 6, 3), and round 5 was the first where all three hit (5, 6, 6).

## Every final run
I ran the final step more than once. The Gemini creator was frozen before the first run and never learned from these days. On target out of 9, trained and untrained: 28–30 Dec 5 and 2; 9–11 Nov 7 and 1; 29–31 Dec 8 and 1 (31 Dec news was incomplete); submitted, 30 Dec–1 Jan, 8 and 3. The 30 Dec puzzle is the same one as in the third run, replayed from cache; 31 Dec was made again with the full news.

On 2 January I briefly lost access to Gemini. I stopped one run on another model after one puzzle (8, 6, 7), then retrained from round 1 with `glm-5.3-flash-free`. Its rounds 4 and 5 were fully on target, but its finals were too easy: 3 of 9 (`output/glm`). When Gemini came back I returned to the original creator, and chose that run before seeing its scores. So the method works with another model, but its tuning does not carry over as well.

## Where the player is unlike a real person
- It knows far more than a casual reader, so it can solve names it never read about.
- It remembers every article perfectly and never misreads a clue.
- It guesses each clue once and never comes back to it after filling crossings.
- It is told at once whether an entry is right, as in an app but not on paper.
- It never gets bored: giving up is only a miss counter. It cannot say if a puzzle was fun.
- The same model writes and solves the clues, which probably makes them easier for it.
