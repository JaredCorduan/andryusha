#!/usr/bin/env python3
import argparse
from collections.abc import Iterable
from itertools import islice
from pathlib import Path

from andryusha import train, generate

DEFAULT_DATA = Path(__file__).parent / "nltk_names.txt"


def load(paths: Iterable[Path]) -> list[str]:
    names: list[str] = []
    for p in paths:
        names.extend(p.read_text().splitlines())
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate names with a Markov chain.")
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=10,
        help="number of names to generate (default: 10)",
    )
    parser.add_argument(
        "-o", "--order", type=int, default=3, help="model order (default: 3)"
    )
    parser.add_argument(
        "-p",
        "--prior",
        type=float,
        default=0.0,
        help="smoothing prior between 0 and 1 (default: 0.0)",
    )
    parser.add_argument(
        "-s", "--seed", type=int, default=None, help="random seed for reproducibility"
    )
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        action="append",
        help="training data file, one name per line; pass multiple times to mix datasets (default: bundled NLTK names)",
    )
    args = parser.parse_args()

    paths = args.file or [DEFAULT_DATA]
    training_names = set(load(paths))
    model = train(list(training_names), order=args.order, prior=args.prior)

    novel = (
        name for name in generate(model, seed=args.seed) if name not in training_names
    )
    for name in islice(novel, args.count):
        print(name)


if __name__ == "__main__":
    main()
