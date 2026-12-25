"""Which words change, and which letters take the place of the old ones."""

import itertools
import random

import pytest

from render.wording import (
    Front,
    Line,
    Sign,
    choose,
    fits,
    places,
    rewrite,
    rude,
    spans,
    within_reach,
)
from stillyourproduct.types import Change

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
POOL = [Sign(c, 4.0 + (i * 7 % 5) / 2, source=(9, i)) for i, c in enumerate(LETTERS)]


def line(text: str, cap: float = 10.0, pool: list[Sign] = POOL, kind: str = "plain") -> Line:
    signs = tuple(None if c == " " else Sign(c, 5.0, 6.0 * i) for i, c in enumerate(text))
    return Line(signs, cap, tuple(pool), kind)


def front(*lines: Line) -> Front:
    return Front(lines, wide=100.0, tall=200.0)


def word(old: str, pool: list[Sign], seed: int = 1) -> str:
    new = choose([Sign(c, 5.0) for c in old], pool, random.Random(seed))
    assert new is not None
    return "".join(n.char if n else o for n, o in zip(new, old, strict=True))


# Letters


def test_a_letter_gives_way_to_one_of_its_own_kind() -> None:
    assert fits("a", "e") and fits("B", "K") and fits("3", "7")
    assert not any(fits(*pair) for pair in ("aa", "aA", "bB", "ak", "3k", "k3", "-k", "k-"))


@pytest.mark.parametrize("pair", ["OQ", "CG", "UV", "MN", "EF", "il", "ce", "nh", "vy", "38", "17"])
def test_letters_that_look_alike_are_no_change(pair: str) -> None:
    """A reader could miss such a change, so it would be no fair test."""
    assert not fits(*pair) and not fits(*reversed(pair))


@pytest.mark.parametrize("seed", range(20))
def test_every_letter_of_a_word_changes_and_nothing_else(seed: int) -> None:
    new = word("Quince-24", POOL, seed)
    assert len(new) == 9 and new[6] == "-"
    assert all(a != b for i, (a, b) in enumerate(zip("Quince-24", new, strict=True)) if i != 6)
    assert [c.isupper() for c in new] == [c.isupper() for c in "Quince-24"]
    assert [c.isdigit() for c in new] == [c.isdigit() for c in "Quince-24"]


def test_a_new_word_is_as_wide_as_the_old_one() -> None:
    old = [Sign(c, 5.0) for c in "marmalade"]
    widths = []
    for seed in range(20):
        new = choose(old, POOL, random.Random(seed))
        assert new is not None
        widths.append(sum(n.width for n in new if n))
    assert all(abs(width - 45) <= 0.5 for width in widths)


def test_the_print_may_not_have_the_right_kind_of_letter() -> None:
    """A large word on a scan may be the only one in its print."""
    fuel = [Sign(c, 5.0, source=(0, i)) for i, c in enumerate("FUEL")]
    assert word("FUEL", fuel) == "LEUF"
    # No other vowel: another letter of the same case is better than none.
    new = word("TAX", [Sign(c, 5.0) for c in "TAX"])
    assert all(a != b for a, b in zip("TAX", new, strict=True))
    # The only figure stays, and so does a sign that has no kind.
    assert word("A5+", [Sign(c, 5.0) for c in "KM5+"])[1:] == "5+"
    assert choose([Sign("5", 5.0)], [Sign("5", 5.0)], random.Random(1)) is None


def test_letters_that_touch_others_are_not_taken() -> None:
    pool = [Sign("K", 5.0, free=False), Sign("R", 5.0)]
    assert {word("T", pool, seed) for seed in range(9)} == {"R"}


def test_no_rude_words() -> None:
    assert not rude("Quince") and not rude("GLOBE")
    # The list holds hashes. This mild word stands for the others.
    assert rude("damn") and rude("DAMN") and rude("goldamnex")
    few = [Sign(c, 5.0) for c in "damn"]
    found = {word("ketk", few, seed) for seed in range(300)}
    assert "dadn" in found and "danm" in found
    assert "damn" not in found


# Places


def test_each_size_changes_more_than_the_one_before() -> None:
    label = front(line("GLOBE LAMP"), line("warm white", 9), line("not dimmable", 2))
    areas = []
    for size in (1, 2, 3, 4):
        for region in places(label, size, "a key"):
            changed = spans(label, region)
            areas.append((size, sum(stop - start for _, start, stop in changed)))
    assert [size for size, _ in areas] == [1, 1, 2, 2, 3, 3, 4, 4]
    by_size = [[n for s, n in areas if s == size] for size in (1, 2, 3, 4)]
    assert by_size[0] == [1, 1]
    assert max(by_size[1]) < min(by_size[2]) <= max(by_size[2]) < min(by_size[3])


def test_large_print_is_changed_where_there_is_some() -> None:
    label = front(line("GLOBE LAMP", 10), line("tiny words here", 1))
    for key in range(30):
        for size in (1, 2, 3):
            for region in places(label, size, key):
                assert region.split(".")[0] == "0"
    # Otherwise the largest.
    small = front(line("less", 2), line("least", 1))
    assert all(region.startswith("0") for region in places(small, 2, 5))


def test_a_word_that_can_hardly_change_is_not_chosen() -> None:
    """On a scan the print of a word may hold no other letter that would fit."""
    alone = [Sign(c, 5.0) for c in "T5"]
    label = front(line("T5", 10, alone), line("LAMP", 10))
    for key in range(20):
        for size in (1, 2):
            assert all(region.startswith("1") for region in places(label, size, key))


def test_a_word_is_not_chosen_if_nothing_like_a_word_can_be_made_there() -> None:
    """With one letter to choose from, all of it would be that letter."""
    label = front(line("bad", 10, [Sign("f", 5.0)]), line("LAMP", 10))
    for key in range(20):
        for size in (1, 2, 3):
            assert all(region.startswith("1") for region in places(label, size, key))


def test_a_line_that_can_change_only_in_part_is_not_chosen() -> None:
    alone = [Sign(c, 5.0) for c in "18mm"]
    label = front(line("18 mm", 10, alone), line("LAMP", 10))
    for key in range(20):
        assert places(label, 3, key) == ("1", "1")


def test_a_name_with_one_word_on_each_line_counts_as_one_line() -> None:
    label = front(line("DISH"), line("SOAP"), line("spruce and salt", 2))
    for region in places(label, 3, "x"):
        assert region == "0+1"
        assert [i for i, *_ in spans(label, region)] == [0, 1]


def test_a_name_is_one_even_if_its_lines_have_different_letters_to_choose_from() -> None:
    """On a scan a line without a p or a g gets no letter that reaches down like one."""
    flat = [sign for sign in POOL if sign.char not in "gjpqy"]
    label = front(line("Dish"), line("Soap", pool=flat), line("spruce and salt", 2))
    assert places(label, 3, "x") == ("0+1", "0+1")
    # Two words that look different or stand apart aren't a name.
    for lines in (
        (line("DISH"), line("SOAP", kind="bold")),
        (line("DISH"), line("spruce and salt", 2, kind="thin"), line("SOAP")),
    ):
        assert "+" not in "".join(
            region for key in range(9) for region in places(front(*lines), 3, key)
        )


def test_a_line_of_several_words_comes_before_a_single_word() -> None:
    """A line that is a single word changes no more than a change of one word does."""
    label = front(line("GREASE", 10, kind="bold"), line("FOR EVERY CHAIN", 9))
    for key in range(20):
        assert places(label, 3, key) == ("1", "1")
    # But not if it is too small for a clear change.
    small = front(line("GREASE", 10, kind="bold"), line("for every chain", 1))
    assert places(small, 3, 1) == ("0", "0")


def test_the_two_variants_change_different_words_if_they_can() -> None:
    label = front(line("GLOBE LAMP LIGHT"))
    for key in range(20):
        one, two = places(label, 2, key)
        assert one != two
        assert places(label, 2, key) == (one, two)
    assert len({places(label, 2, key) for key in range(20)}) > 2
    alone = front(line("GLOBE"))
    assert places(alone, 2, 1) == ("0.0", "0.0")


def test_a_word_that_can_change_in_one_way_only_is_a_last_resort() -> None:
    """On a scan the print of a large word may hold just one other letter for each place."""
    pool = [Sign("o", 5.0), Sign("f", 5.0)]
    few, small = line("as", 40, pool, "name"), line("us", 5, pool, "claim")
    for key in range(20):
        for size in (2, 3):
            assert all(
                region[0] == "1" for region in places(front(few, line("LAMP", 5)), size, key)
            )
        for size in (1, 2, 3):
            one, two = places(front(few, small), size, key)
            assert one != two
    # A single letter that can change, in one way.
    one, two = places(front(line("as", 40, [pool[0], Sign("f", 9.0)]), small), 1, 1)
    assert "0.0.0" in (one, two) and one != two


def test_a_place_is_line_word_and_letter() -> None:
    label = front(line("GLOBE LAMP"), line("warm"))
    assert spans(label, "0") == [(0, 0, 10)]
    assert spans(label, "0.1") == [(0, 6, 10)]
    assert spans(label, "0.1.2") == [(0, 8, 9)]
    assert spans(label, "0+1") == [(0, 0, 10), (1, 0, 4)]
    assert spans(label, "all") == [(0, 0, 10), (1, 0, 4)]


def test_words_without_letters_are_left_alone() -> None:
    label = front(line("SALT + OIL"))
    found = {places(label, size, key) for size in (1, 2) for key in range(40)}
    spots = {spans(label, region)[0] for region in itertools.chain(*found)}
    assert spots and all(start != 5 for _, start, _ in spots)


def test_a_new_letter_reaches_no_further_than_the_old_ones_of_its_case() -> None:
    line = [Sign("H", 5, high=7), Sign("a", 4, high=5), None, Sign("l", 1, high=8), Sign("4", 4)]
    pool = [
        *(Sign("K", 5, high=7.1), Sign("Q", 5, high=7, low=2), Sign("n", 4, high=5)),
        *(Sign("g", 4, high=5, low=2), Sign("b", 4, high=8), Sign("7", 4, high=3)),
    ]
    assert "".join(sign.char for sign in within_reach(pool, line, 0.2)) == "Knb"
    # Without an old letter of its case there is nothing to compare with, so it stays out.
    assert within_reach(pool, [Sign("7", 4, high=9, low=9)], 0) == (pool[-1],)


def test_a_sign_that_stays_must_not_touch_what_changes() -> None:
    pool = [Sign(c, 5.0) for c in "FUELS"]
    free, stuck = Sign("&", 5.0), Sign("&", 5.0, free=False)
    assert choose([Sign("G", 5.0), free, Sign("K", 5.0)], pool, random.Random(1)) is not None
    assert choose([Sign("G", 5.0), stuck, Sign("K", 5.0)], pool, random.Random(1)) is None


def test_two_ways_differ_even_with_few_letters() -> None:
    pool = [Sign(c, 5.0) for c in "DISHSOAP"]
    label = front(line("DISH SOAP", pool=pool))
    for size, region in ((1, "0.0.0"), (2, "0.1"), (3, "0"), (4, "all")):
        one, two = (
            [w.text(label) for w in rewrite(label, change(size, variant, region), "a product")]
            for variant in (1, 2)
        )
        assert one != two, region


def change(size: int, variant: int, region: str) -> Change:
    return Change(kind="text", size=size, variant=variant, region=region, seed=1)
