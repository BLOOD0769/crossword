# News Crossword Engine

A creator builds a connected 9×9 crossword with eight entries from one day's news. A fixed player solves the same grid as three personas. The creator updates its clue-selection policy from their attempts and is evaluated on three separate dates.

## Run

Python 3.10+ is sufficient. The engine uses the Python standard library and the run is offline.

```bash
python run.py
python check_puzzle.py results/final-1.json results/final-2.json results/final-3.json
```

One run trains on December 23–27, 2026 and evaluates on December 28–30, 2026. The final date is the day before the December 31 submission date used for this run. The run regenerates its results from the archived inputs and a fresh policy.

| File | Contents |
| --- | --- |
| `results/final-1.json`, `final-2.json`, `final-3.json` | Held-out puzzles with source URLs and the three persona traces |
| `results/improvement-log.json` | Five round records with scores, clue modes, and changes to learned rates and corrections |
| `results/held-out-comparison.json` | Trained and cold-start results on the same dates |
| `results/creator-state.json` | Frozen policy after round five |
| `results/training/` and `results/baseline/` | Individual puzzles and attempt traces used to audit the comparison |

## Creator

The dated edition is an input to the engine. The creator extracts 3–9-letter entries from proper names and topical vocabulary. It makes fill-in-the-blank clues from sentences that contain each entry and retains the publisher URL and publication date for that sentence's story. It generates three types of clue where the text supports them.

- **Headline** masks a term in the headline.
- **Body, named in headline** masks a term in the article body that also appears in its headline.
- **Body only** masks a term that appears in the body alone.

Bounded backtracking grows boards through matching letters. A new entry must share a perpendicular crossing, fit within nine rows and columns, and avoid unintended adjacent runs. The search prefers multiple topics and distinct stories. A date-derived seed gives the trained creator and the cold-start baseline the same candidate boards. The policy chooses a board and clue variants by weighing story coverage and how close it expects each persona to get to 5.5 solves.

After each round the judge reports correct guesses, misses, blanks and the end of each play. The creator updates smoothed solve rates by persona, clue type and whether the topic is in the persona's reading interests. It also updates a per-persona correction using the difference between predicted and actual solve counts. The log records both changes. No learning occurs during either held-out run.

## Player

Each persona reads every headline and the complete local article bodies in its own topic. The player receives slot positions and lengths, clue text, topics and its reading material. A judge holds the answer key and returns a Boolean result for each submitted guess. Correct guesses add crossing letters to the player's board. A length and crossing filter restricts guesses, and a lexical ranker scores their fit to the clue. It submits blanks when its confidence is low. Each persona starts with a fresh board and stops after three, four or six consecutive misses, respectively.

The supplied editions contain concise, independently paraphrased briefs, with links to the original coverage. The bodies are the full local briefs. A human reader brings background knowledge and semantic reasoning, and may revisit clues after learning more letters. This player uses a fixed retrieval heuristic and gives each slot one attempt.

## Evaluation

| Held-out date | Cold start, sports / entertainment / current affairs | Trained, sports / entertainment / current affairs |
| --- | --- | --- |
| December 28 | 4 / 5 / 5 | 6 / 6 / 6 |
| December 29 | 5 / 4 / 5 | 6 / 6 / 6 |
| December 30 | 6 / 6 / 4 | 6 / 6 / 4 |

The trained policy put 8 of 9 plays in the 5–6 range, compared with 6 of 9 at cold start. Mean distance from the target band fell from 0.333 to 0.111 words. The current affairs persona still solved four on December 30. The experiment measures calibration against the fixed player on three dates.

## Use different dates

Put one `YYYY-MM-DD.json` file per day in a news directory. Use the supplied editions as examples. Each edition has `news_date`, a map of `sources` with `title`, `url` and `published_date`, and `articles` with `topic`, `headline`, `body` and a `source` ID. Supply enough short proper names and topical terms across several distinct articles per topic. Normalize publication dates to the calendar used for your submission.

Run `python run.py --help` for `--news`, `--train`, `--final`, `--submission-date` and `--out`. The five training dates and three final dates must all differ. Include the day before submission in the final dates. A fresh run starts from the same priors and learns on the supplied training dates.
