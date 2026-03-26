from itertools import islice
from pathlib import Path

from andryusha import train, generate, ngrams, backoff, letters, Model


def take(gen, n):
    return list(islice(gen, n))

NAMES = (Path(__file__).parent / "nltk_names.txt").read_text().splitlines()

EXPECTED_SEED_42 = [
    "Margler", "Hali", "Claris", "Rog", "Velmirah", "Wenorene", "Dagmandee",
    "Dunc", "Odette", "Stace", "Crystasia", "Leophey", "Bailica", "Zeus",
    "Orell", "Inigo", "Corenda", "Kip", "Fayton", "Suke",
]


def test_deterministic_output():
    model = train(NAMES, order=3, prior=0.0)
    assert take(generate(model, seed=42), 20) == EXPECTED_SEED_42


def test_prior():
    model = train(NAMES, order=3, prior=0.5)
    assert take(generate(model, seed=42), 20) != EXPECTED_SEED_42


def test_edge_cases_produce_output():
    cases = [
        dict(data=NAMES, order=1, prior=0.0, n=10),
        dict(data=["alice"], order=3, prior=0.0, n=5),
        dict(data=["al", "bo"], order=5, prior=0.0, n=5),
        dict(data=NAMES, order=3, prior=1.0, n=5),
    ]
    for kwargs in cases:
        n = kwargs.pop("n")
        data = kwargs.pop("data")
        model = train(data, **kwargs)
        results = take(generate(model, seed=42), n)
        assert len(results) == n, f"expected {n} names, got {len(results)} for {kwargs}"
        assert all(isinstance(name, str) and len(name) > 0 for name in results)


def assert_raises(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
        assert False, "Should have raised"
    except ValueError:
        pass


def test_empty_data_raises():
    assert_raises(train, [])


def test_bad_order_raises():
    assert_raises(train, ["alice", "bob"], order=0)


def test_bad_prior_raises():
    assert_raises(train, ["alice", "bob"], prior=1.5)


def test_hash_in_data_raises():
    assert_raises(train, ["alice", "b#ob"])


def test_negative_prior_raises():
    assert_raises(train, ["alice", "bob"], prior=-0.1)


def test_negative_order_raises():
    assert_raises(train, ["alice", "bob"], order=-1)


def test_empty_string_in_data():
    model = train([""])
    results = take(generate(model, seed=42), 5)
    assert results == ["", "", "", "", ""]


def test_generate_default_n():
    model = train(NAMES)
    results = take(generate(model, seed=42), 1)
    assert len(results) == 1
    assert isinstance(results[0], str) and len(results[0]) > 0


def test_ngrams_basic():
    assert list(ngrams("ab", 1)) == [("#", "a"), ("a", "b"), ("b", "#")]


def test_ngrams_order_2():
    assert list(ngrams("ab", 2)) == [("##", "a"), ("#a", "b"), ("ab", "#")]


def test_backoff_falls_back():
    model = train(["ab"], order=3)
    # "ab" is too short for any full order-3 context beyond the padded start,
    # so asking for a context never seen at order 3 should fall back
    full_context = "xyz"
    assert backoff(model, full_context) is None
    # a context that exists at order 1 (from the padding/word) should resolve
    assert backoff(model, "a") is not None


def test_backoff_prefers_longest_match():
    model = train(NAMES, order=3)
    # find a context that exists at both order 2 and order 3
    order3 = [ctx for ctx in model.chains if len(ctx) == 3]
    ctx3 = order3[0]
    ctx2 = ctx3[-2:]
    # backoff with the full 3-char suffix available should return the order-3 weights
    assert backoff(model, ctx3) == model.chains[ctx3]
    # if only the last 2 chars match, it falls back to order 2
    assert backoff(model, "!" + ctx2) == model.chains[ctx2]


def test_train_does_not_mutate_input():
    data = ["alice", "bob", "charlie"]
    original = data.copy()
    train(data)
    assert data == original


def test_generated_names_use_training_alphabet():
    data = ["alice", "bob"]
    model = train(data, order=2, prior=0.0)
    allowed = set(model.alphabet) - {"#"}
    for name in take(generate(model, seed=7), 20):
        assert set(name) <= allowed, f"{name!r} has chars outside {allowed}"


def test_unicode_data():
    model = train(["José", "Müller", "Björk"], order=2, prior=0.0)
    results = take(generate(model, seed=42), 10)
    assert len(results) == 10
    assert all(len(name) > 0 for name in results)


def test_model_structure():
    model = train(["alice", "bob"], order=2, prior=0.0)
    assert model.order == 2
    assert model.alphabet[0] == "#"
    assert set(model.alphabet[1:]) == set("abceilo")
    assert len(model.chains) > 0
    assert all(isinstance(v, list) for v in model.chains.values())


def test_letters_terminates():
    import random
    model = train(["ab"], order=1, prior=0.0)
    rng = random.Random(0)
    result = list(letters(model, rng))
    assert all(ch != "#" for ch in result)
    assert len(result) < 1000


def test_generate_no_seed():
    model = train(NAMES)
    results = take(generate(model), 5)
    assert len(results) == 5
    assert all(isinstance(name, str) and len(name) > 0 for name in results)


def test_chain_weights():
    model = train(["aa"], order=1, prior=0.0)
    # alphabet is ["#", "a"]
    # ngrams("aa", 1): ("#","a"), ("a","a"), ("a","#")
    # counts: "#" -> {a:1}, "a" -> {a:1, #:1}
    assert model.chains["#"] == [0.0, 1.0]   # only "a" follows "#"
    assert model.chains["a"] == [1.0, 1.0]   # both "#" and "a" follow "a"


def test_chain_weights_with_prior():
    model = train(["aa"], order=1, prior=0.5)
    assert model.chains["#"] == [0.5, 1.5]
    assert model.chains["a"] == [1.5, 1.5]


def test_backoff_none_produces_empty_name():
    # A model where the only chain entry is the start context,
    # and it always produces "#" (terminate immediately)
    model = train([""], order=1, prior=0.0)
    # The only ngram is ("#", "#"), so chains = {"#": [1.0]}
    # letters() calls backoff with context "#", gets weights, picks "#", breaks
    results = take(generate(model, seed=0), 3)
    assert results == ["", "", ""]


def test_generated_names_are_capitalized():
    # prior=0.0 is crucial: with prior>0 lowercase could follow "#",
    # since capitalization is emergent from the training data, not enforced by code
    model = train(NAMES, order=3, prior=0.0)
    results = take(generate(model, seed=42), 20)
    assert all(name[0].isupper() for name in results if name)


def test_duplicate_training_data_affects_weights():
    single = train(["ab"], order=1, prior=0.0)
    double = train(["ab", "ab"], order=1, prior=0.0)
    # "a" follows "#" in both, but counts should differ
    # With one "ab": "#" -> {a:1}, "a" -> {b:1}, "b" -> {#:1}
    # With two "ab": "#" -> {a:2}, "a" -> {b:2}, "b" -> {#:2}
    assert single.chains != double.chains
    # Verify the specific doubling
    idx_a = single.alphabet.index("a")
    assert double.chains["#"][idx_a] == 2 * single.chains["#"][idx_a]


def test_single_character_training_data():
    model = train(["a"], order=2, prior=0.0)
    results = take(generate(model, seed=42), 10)
    assert len(results) == 10
    assert all(name == "a" for name in results)


def test_letters_stops_when_backoff_returns_none():
    import random
    # Construct a Model where backoff will return None after the first letter
    # Only the start context "#" has weights, pointing to "a",
    # but "a" has no entry in chains so backoff returns None
    model = Model(order=1, alphabet=["#", "a"], chains={"#": [0.0, 1.0]})
    rng = random.Random(0)
    result = list(letters(model, rng))
    assert result == ["a"]


def test_high_order_full_corpus():
    model = train(NAMES, order=5, prior=0.0)
    results = take(generate(model, seed=42), 20)
    assert len(results) == 20
    assert all(isinstance(name, str) and len(name) > 0 for name in results)
    # Higher order should produce more realistic (longer) names
    allowed = set(model.alphabet) - {"#"}
    for name in results:
        assert set(name) <= allowed


def test_ngrams_empty_string():
    assert list(ngrams("", 1)) == [("#", "#")]
    assert list(ngrams("", 2)) == [("##", "#")]


def test_chain_weights_match_alphabet_length():
    for order in (1, 2, 3):
        model = train(NAMES, order=order, prior=0.0)
        for ctx, weights in model.chains.items():
            assert len(weights) == len(model.alphabet), (
                f"context {ctx!r} has {len(weights)} weights "
                f"but alphabet has {len(model.alphabet)} entries"
            )
