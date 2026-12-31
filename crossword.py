"""Create and solve dated news crosswords with a feedback-trained creator."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from itertools import product
from math import log1p
from random import Random
import re
import unicodedata
from urllib.parse import urlparse

SIZE = 9
TOPICS = ("sports", "entertainment", "current_affairs", "other")
PERSONAS = {
    "sports_fan": ("sports", 3),
    "entertainment_fan": ("entertainment", 4),
    "current_affairs_fan": ("current_affairs", 6),
}
DIRECTIONS = {"across": (0, 1), "down": (1, 0)}
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
STOP = set("""
    a an about after again against ahead all also and announced are as at back been before being
    both but by can could day did each far first for from full get go going had has have her
    here high him his how into is it its last later like made make many may more most much
    named near new next now off on one only or other our out over part past per put raised
    said says second set she since some such take than that the their them then there these
    they third this those through time to today top took two under up upon use very was week
    were what when where which while who will with within won would year
    monday tuesday wednesday thursday friday saturday sunday january february march april
    may june july august september october november december
""".split())
NEWS_TERMS = set("""
    actor actress album anthem apology appeal award batter batting bill blitz board bowler
    cabinet cameo captain census ceasefire chess cinema club coach comedy congress court
    debut director draft drama draw election envoy festival film final goals gold hearing
    hockey innings league market medal ministry movie opener palace pension player police
    poster premiere prize producer protest race rankings rapid rate rating record release
    rescue rocket runner scene screen sequel series singer squad stadium standoff strike
    summit surgery tennis test title toss trophy trailer truce visas wicket winner winter
""".split())


@dataclass(frozen=True)
class Article:
    topic: str
    headline: str
    body: str
    title: str
    url: str
    published_date: str


@dataclass(frozen=True)
class Clue:
    mode: str
    text: str


@dataclass(frozen=True)
class Candidate:
    answer: str
    article: Article
    clues: tuple[Clue, ...]
    quality: float


@dataclass(frozen=True, order=True)
class Placement:
    answer: str
    row: int
    col: int
    direction: str


@dataclass(frozen=True)
class Slot:
    id: str
    clue: str
    topic: str
    cells: tuple[tuple[int, int], ...]


def load_edition(raw: dict, expected_date: str) -> list[Article]:
    date.fromisoformat(expected_date)
    if raw["news_date"] != expected_date:
        raise ValueError(f"expected news for {expected_date}, got {raw['news_date']}")
    articles = []
    for item in raw["articles"]:
        article = Article(
            topic=item["topic"],
            headline=item["headline"].strip(),
            body=item["body"].strip(),
            **raw["sources"][item["source"]],
        )
        url = urlparse(article.url)
        if (article.topic not in TOPICS or not article.headline or not article.body
                or not article.title or url.scheme not in ("http", "https") or not url.netloc
                or article.published_date != expected_date):
            raise ValueError(f"invalid edition article for {expected_date}: {article.headline}")
        articles.append(article)
    if not articles:
        raise ValueError(f"empty edition for {expected_date}")
    return articles


def normalize(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).upper()
    return re.sub(r"[^A-Z]", "", plain)


def sentences(body: str) -> list[str]:
    return [sentence.strip() for sentence in SENTENCE_END.split(body) if sentence.strip()]


def terms(text: str) -> set[str]:
    return {
        match.group().casefold()
        for match in WORD.finditer(text)
        if len(match.group()) >= 3 and match.group().casefold() not in STOP
    }


def spans(sentence: str):
    """Return single words and adjacent two-word spans with their source offsets."""
    matches = list(WORD.finditer(sentence))
    for index, match in enumerate(matches):
        yield match.start(), match.end(), match.group()
        if index + 1 < len(matches):
            following = matches[index + 1]
            if sentence[match.end():following.start()].isspace():
                yield match.start(), following.end(), sentence[match.start():following.end()]


def possible_entry(surface: str, start: int) -> bool:
    pieces = surface.split()
    if any(piece.casefold() in STOP or len(piece) < 2 for piece in pieces):
        return False
    if len(pieces) == 2:
        return all(piece.istitle() and piece.casefold() not in NEWS_TERMS for piece in pieces)
    return (pieces[0].casefold() in NEWS_TERMS
            or pieces[0].istitle() and start > 0)


def extract_candidates(articles: list[Article]) -> dict[str, Candidate]:
    candidates = {}
    for article in articles:
        variants = defaultdict(dict)
        proper = set()
        headline_answers = set()
        for index, sentence in enumerate([article.headline, *sentences(article.body)]):
            for start, end, surface in spans(sentence):
                answer = normalize(surface)
                if not 3 <= len(answer) <= SIZE or not possible_entry(surface, start):
                    continue
                if index == 0:
                    headline_answers.add(answer)
                clue = f"{sentence[:start]}____{sentence[end:]}".strip()
                if len(terms(clue)) < 2 or answer in normalize(clue):
                    continue
                mode = "headline" if index == 0 else "body_named" if answer in headline_answers else "body_only"
                current = variants[answer].get(mode)
                if current is None or abs(len(clue) - 61) < abs(len(current) - 61):
                    variants[answer][mode] = clue
                if surface.istitle():
                    proper.add(answer)
        for answer, choices in variants.items():
            options = tuple(Clue(mode, clue) for mode, clue in choices.items())
            quality = (0.20 * (answer in proper) + 0.10 * (4 <= len(answer) <= 8)
                       + 0.12 * (len(options) > 1))
            candidate = Candidate(answer, article, options, quality)
            if answer not in candidates or candidate.quality > candidates[answer].quality:
                candidates[answer] = candidate
    return candidates


def cells_for(row: int, col: int, direction: str, length: int) -> tuple[tuple[int, int], ...]:
    dr, dc = DIRECTIONS[direction]
    return tuple((row + dr * offset, col + dc * offset) for offset in range(length))


def options_for(answer: str, board: dict, bounds: tuple[int, int, int, int],
                occupied_by_letter: dict):
    top, left, bottom, right = bounds
    for index, letter in enumerate(answer):
        for row, col, prior_direction in occupied_by_letter.get(letter, ()):
            direction = "down" if prior_direction == "across" else "across"
            dr, dc = DIRECTIONS[direction]
            start_row, start_col = row - index * dr, col - index * dc
            end_row, end_col = start_row + (len(answer) - 1) * dr, start_col + (len(answer) - 1) * dc
            if (max(bottom, end_row) - min(top, start_row) >= SIZE
                    or max(right, end_col) - min(left, start_col) >= SIZE):
                continue
            if (start_row - dr, start_col - dc) in board or (end_row + dr, end_col + dc) in board:
                continue

            crossings = 0
            for (r, c), char in zip(cells_for(start_row, start_col, direction, len(answer)), answer):
                existing = board.get((r, c))
                if existing:
                    if existing[0] != char or direction in existing[1:]:
                        break
                    crossings += 1
                elif (r + dc, c + dr) in board or (r - dc, c - dr) in board:
                    break
            else:
                yield Placement(answer, start_row, start_col, direction), crossings


def add_word(board: dict, placement: Placement) -> dict:
    result = board.copy()
    for point, letter in zip(cells_for(placement.row, placement.col, placement.direction,
                                       len(placement.answer)), placement.answer):
        current = result.get(point, (letter,))
        result[point] = (*current, placement.direction)
    return result


def build_layouts(candidates: dict[str, Candidate], rng: Random, limit: int = 28):
    """Grow through legal crossings, with bounded backtracking and diverse restarts."""
    answers = sorted(candidates)
    roots = answers.copy()
    rng.shuffle(roots)
    roots.sort(key=lambda answer: rng.random() + 0.35 * candidates[answer].quality, reverse=True)

    for balance in (True, False):
        layouts = []
        for root in roots[:40]:
            budget = 180

            def grow(words: tuple[Placement, ...], board: dict, used: set[str]):
                nonlocal budget
                budget -= 1
                if len(words) == 8:
                    return words, board
                if budget <= 0:
                    return None
                counts = Counter(candidates[word.answer].article.topic for word in words)
                stories = {candidates[word.answer].article.headline for word in words}
                occupied = defaultdict(list)
                for (row, col), cell in board.items():
                    if len(cell) == 2:
                        occupied[cell[0]].append((row, col, cell[1]))
                rows, cols = zip(*board)
                bounds = min(rows), min(cols), max(rows), max(cols)
                moves = []
                for answer in answers:
                    item = candidates[answer]
                    topic = item.article.topic
                    if answer in used:
                        continue
                    if balance and (counts[topic] >= 3 or item.article.headline in stories):
                        continue
                    for placement, crossings in options_for(answer, board, bounds, occupied):
                        score = (item.quality + 0.18 * crossings - 0.35 * counts[topic]
                                 - 0.38 * (item.article.headline in stories) + rng.random())
                        moves.append((score, placement))
                moves.sort(reverse=True)
                for _, placement in moves[:12]:
                    result = grow((*words, placement), add_word(board, placement),
                                  used | {placement.answer})
                    if result or budget <= 0:
                        return result
                return None

            first = Placement(root, 0, 0, "across")
            layout = grow((first,), add_word({}, first), {root})
            if layout:
                layouts.append(layout)
                if len(layouts) == limit:
                    break
        if layouts:
            return layouts
    raise ValueError("no connected 9x9 layout found; provide more varied article text")


PRIORS = {
    "headline": (0.95, 0.95),
    "body_named": (0.47, 0.93),
    "body_only": (0.23, 0.93),
}
PRIOR_WEIGHT = 5
TARGET = 5.5


@dataclass
class Policy:
    evidence: dict[tuple[str, str, bool], list[int]] = field(default_factory=dict)
    offsets: dict[str, float] = field(default_factory=lambda: dict.fromkeys(PERSONAS, 0.0))

    def probability(self, persona: str, mode: str, native: bool) -> float:
        hits, tries = self.evidence.get((persona, mode, native), (0, 0))
        return (PRIORS[mode][native] * PRIOR_WEIGHT + hits) / (PRIOR_WEIGHT + tries)

    def predict(self, persona: str, choices: list[tuple[Candidate, Clue]]) -> float:
        topic = PERSONAS[persona][0]
        return self.offsets[persona] + sum(
            self.probability(persona, clue.mode, topic == item.article.topic)
            for item, clue in choices
        )

    def state(self) -> dict:
        return {
            "offsets": {persona: round(value, 4) for persona, value in self.offsets.items()},
            "solve_rates": {
                f"{persona}/{mode}/{'own' if native else 'other'}": {
                    "correct": observations[0], "attempts": observations[1],
                    "estimate": round(self.probability(persona, mode, native), 4),
                }
                for (persona, mode, native), observations in sorted(self.evidence.items())
            },
        }

    def learn(self, feedback: list[dict], choices: dict[str, tuple[Candidate, Clue]]) -> dict:
        before = self.state()
        predicted = {persona: self.predict(persona, list(choices.values())) for persona in PERSONAS}
        for play in feedback:
            persona = play["persona"]
            for attempt in play["outcomes"]:
                item, clue = choices[attempt["word"]]
                key = (persona, clue.mode, PERSONAS[persona][0] == item.article.topic)
                observations = self.evidence.setdefault(key, [0, 0])
                observations[0] += attempt["correct"]
                observations[1] += 1
            residual = play["words_solved"] - predicted[persona]
            self.offsets[persona] = max(-1.2, min(1.2, self.offsets[persona] + 0.28 * residual))
        after = self.state()
        return {
            "expected_before_play": {persona: round(value, 2) for persona, value in predicted.items()},
            "offset_change": {
                persona: {"before": before["offsets"][persona], "after": after["offsets"][persona]}
                for persona in PERSONAS
            },
            "solve_rate_changes": {
                key: {"before": before["solve_rates"].get(key), "after": value}
                for key, value in after["solve_rates"].items()
                if value != before["solve_rates"].get(key)
            },
        }


def choose_layout(layouts, candidates: dict[str, Candidate], policy: Policy):
    best_score = float("inf")
    best = None
    for placements, board in layouts:
        entries = [candidates[placement.answer] for placement in placements]
        counts = Counter(item.article.topic for item in entries)
        gaps = sum(max(0, 2 - counts[topic]) for topic, _ in PERSONAS.values())
        stories = len({item.article.headline for item in entries})
        layout_penalty = 0.45 * gaps + 0.17 * (8 - stories) - 0.10 * sum(item.quality for item in entries)
        for clues in product(*(item.clues for item in entries)):
            choices = list(zip(entries, clues))
            predictions = [policy.predict(persona, choices) for persona in PERSONAS]
            score = (layout_penalty + sum((prediction - TARGET) ** 2 for prediction in predictions)
                     + 0.018 * sum(clue.mode == "body_only" for clue in clues))
            if score < best_score:
                best_score = score
                best = placements, board, choices
    return best


def create(articles: list[Article], news_date: str, puzzle_id: str, policy: Policy, seed: int):
    candidates = extract_candidates(articles)
    layouts = build_layouts(candidates, Random(f"{seed}/{news_date}"))
    placements, board, choices = choose_layout(layouts, candidates, policy)
    rows, cols = zip(*board)
    top = min(rows) - (SIZE - (max(rows) - min(rows) + 1)) // 2
    left = min(cols) - (SIZE - (max(cols) - min(cols) + 1)) // 2
    grid = ["".join(board.get((r, c), ("#",))[0] for c in range(left, left + SIZE))
            for r in range(top, top + SIZE)]
    starts = sorted({(placement.row, placement.col) for placement in placements})
    numbers = {point: number for number, point in enumerate(starts, start=1)}
    words = []
    chosen = {}
    for placement, (candidate, clue) in sorted(
        zip(placements, choices), key=lambda entry: (entry[0].row, entry[0].col, entry[0].direction)
    ):
        number = numbers[placement.row, placement.col]
        word_id = f"{number}{placement.direction[0].upper()}"
        source = candidate.article
        chosen[word_id] = candidate, clue
        words.append({
            "id": word_id,
            "direction": placement.direction,
            "row": placement.row - top + 1,
            "col": placement.col - left + 1,
            "answer": candidate.answer,
            "clue": clue.text,
            "topic": source.topic,
            "source": {"title": source.title, "url": source.url, "published_date": source.published_date},
        })
    return {"puzzle_id": puzzle_id, "news_date": news_date, "grid": grid, "words": words}, chosen


class NewsReader:
    """A fixed lexical retrieval player with no answer-key or creator-policy input."""

    def __init__(self, readings: list[str]):
        self.readings = []
        frequency = Counter()
        for text in readings:
            keywords = terms(text)
            frequency.update(keywords)
            self.readings.append((text, keywords, tuple(spans(text))))
        self.weights = {word: log1p(len(readings) / count) for word, count in frequency.items()}

    def guess(self, slot: Slot, pattern: tuple[str, ...]) -> tuple[float, str]:
        if all(pattern):
            return 2.0, "".join(pattern)
        left, right = slot.clue.casefold().split("____", 1)
        clue_terms = terms(slot.clue)
        total = sum(self.weights.get(word, 2.0) for word in sorted(clue_terms))
        if not total:
            return 0.0, ""
        visible = sum(bool(letter) for letter in pattern)
        scores = {}
        for text, keywords, options in self.readings:
            overlap = sum(self.weights[word] for word in sorted(clue_terms & keywords)) / total
            if overlap < 0.30:
                continue
            for start, end, surface in options:
                answer = normalize(surface)
                if (len(answer) != len(pattern) or any(letter and letter != char
                                                       for letter, char in zip(pattern, answer))
                        or any(piece.casefold() in STOP for piece in surface.split())
                        or answer in normalize(slot.clue)):
                    continue
                matches_template = (left == text[:start].casefold() and right == text[end:].casefold())
                score = 1.55 if matches_template else 0.67 * overlap + 0.09 * visible
                scores[answer] = max(scores.get(answer, 0.0), score)
        ranked = sorted(((score, answer) for answer, score in scores.items()), reverse=True)
        if not ranked:
            return 0.0, ""
        score, answer = ranked[0]
        if score < 0.64 or (len(ranked) > 1 and score - ranked[1][0] < 0.08):
            return 0.0, ""
        return score, answer


def play(slots: tuple[Slot, ...], readings: list[str], who: str, submit):
    topic, limit = PERSONAS[who]
    reader = NewsReader(readings)
    known = {}
    attempts, outcomes = [], []
    remaining = list(slots)
    streak = solved = 0
    while remaining and streak < limit:
        ranked = []
        for slot in remaining:
            pattern = tuple(known.get(point, "") for point in slot.cells)
            score, guess = reader.guess(slot, pattern)
            ranked.append((score, slot.topic == topic, sum(bool(letter) for letter in pattern), slot, guess))
        _, _, _, slot, guess = max(ranked, key=lambda item: item[:3])
        remaining.remove(slot)
        attempts.append({"word": slot.id, "guess": guess})
        correct = bool(guess) and submit(slot.id, guess)
        outcomes.append({"word": slot.id, "correct": correct, "blank": not guess})
        if correct:
            known.update(zip(slot.cells, guess))
            solved += 1
            streak = 0
        else:
            streak += 1
    return (
        {"persona": who, "attempts": attempts, "gave_up": streak >= limit, "words_solved": solved},
        {"persona": who, "outcomes": outcomes, "gave_up": streak >= limit, "words_solved": solved},
    )


def judge(puzzle: dict, articles: list[Article]) -> list[dict]:
    slots = tuple(Slot(word["id"], word["clue"], word["topic"],
                       cells_for(word["row"], word["col"], word["direction"], len(word["answer"])))
                  for word in puzzle["words"])
    key = {word["id"]: word["answer"] for word in puzzle["words"]}

    def submit(word: str, guess: str) -> bool:
        return key[word] == guess

    plays, feedback = [], []
    for persona, (topic, _) in PERSONAS.items():
        readings = [article.headline for article in articles]
        readings += [sentence for article in articles if article.topic == topic for sentence in sentences(article.body)]
        trace, outcome = play(slots, readings, persona, submit)
        plays.append(trace)
        feedback.append(outcome)
    puzzle["plays"] = plays
    return feedback
