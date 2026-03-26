import random
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable
from typing import NamedTuple


class Model(NamedTuple):
    order: int
    alphabet: list[str]
    chains: dict[str, list[float]]


def ngrams(word: str, n: int) -> Generator[tuple[str, str]]:
    padded = "#" * n + word + "#"
    for i in range(len(padded) - n):
        yield padded[i : i + n], padded[i + n]


def train(data: Iterable[str], order: int = 3, prior: float = 0.0) -> Model:
    if not data:
        raise ValueError("training dataset cannot be empty.")
    if order < 1:
        raise ValueError(f"order must be a positive integer (was {order})")
    if not 0 <= prior <= 1:
        raise ValueError(f"prior must be between 0 and 1 (was {prior})")

    chars = sorted({c for word in data for c in word})
    if "#" in chars:
        raise ValueError("training data must not contain '#'")
    alphabet = ["#"] + chars

    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for word in data:
        for n in range(1, order + 1):
            for ctx, ch in ngrams(word, n):
                counts[ctx][ch] += 1

    chains = {
        ctx: [prior + freq[ch] for ch in alphabet] for ctx, freq in counts.items()
    }
    return Model(order, alphabet, chains)


def backoff(model: Model, context: str) -> list[float] | None:
    for n in range(model.order, 0, -1):
        if context[-n:] in model.chains:
            return model.chains[context[-n:]]
    return None


def letters(model: Model, rng: random.Random) -> Generator[str]:
    context = "#" * model.order
    while True:
        weights = backoff(model, context)
        if not weights:
            break
        letter: str = rng.choices(model.alphabet, weights=weights)[0]
        if letter == "#":
            break
        yield letter
        context += letter


def generate(model: Model, seed: int | None = None) -> Generator[str]:
    rng = random.Random(seed)
    while True:
        yield "".join(letters(model, rng))
