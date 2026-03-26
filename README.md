# andryusha

A small, readable Markov chain name generator in under 70 lines of code.

```
$ python cli.py -s 42
Margler
Hali
Claris
Rog
Velmirah
Wenorene
Dagmandee
Dunc
Odette
Stace
```

## Usage

```
python cli.py [-n COUNT] [-o ORDER] [-p PRIOR] [-s SEED] [-f FILE ...]
```

- `-n` — number of names to generate (default: 10)
- `-o` — model order, how many characters of context to use (default: 3). Lower values (1–2) produce more random, surprising names. Higher values (4+) stick closer to the training data.
- `-p` — smoothing prior added to every character count before sampling (default: 0.0, range 0–1). At 0 the model only emits character sequences it has seen in training. Raising it toward 1 flattens the distribution, making rare or novel combinations more likely.
- `-s` — random seed for reproducible output
- `-f` — training data file, one name per line (default: bundled NLTK names). Pass multiple times to mix datasets. Combining sources (e.g. Norse gods + flower names) produces fun mashups.

## As a library

```python
from itertools import islice
from andryusha import train, generate

names = open("nltk_names.txt").read().splitlines()
model = train(names, order=3, prior=0.0)
for name in islice(generate(model, seed=42), 5):
    print(name)
```

## Data

`nltk_names.txt` is the combined name corpus from
[NLTK](https://www.nltk.org/) (`nltk.corpus.names`), distributed under the
[Apache License 2.0](https://github.com/nltk/nltk_data/blob/gh-pages/LICENSE.txt).

## Inspired by

- [samcodes/markov-namegen](https://www.samcodes.co.uk/project/markov-namegen/)
- [bicobus/pyMarkovNameGenerator](https://github.com/bicobus/pyMarkovNameGenerator)
