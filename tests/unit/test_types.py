"""What a change, a pair of pictures and the true answer may say."""

import pytest
from pydantic import ValidationError

from stillyourproduct.types import Change, Pair, Truth

WORD = Change(kind="text", size=2, variant=1, region="4.1", seed=7)
SHAM = WORD.model_copy(update={"sham": True})


def truth(**values: object) -> Truth:
    base: dict[str, object] = {
        "pair_id": "p1",
        "change": WORD,
        "share_of_reference": 0.97,
        "share_of_whole": 0.6,
        "changed_area": 0.004,
        "box_area": 0.02,
        "letter_height": 31.5,
        "clear": True,
    }
    return Truth.model_validate(base | values)


def test_a_change_keeps_its_values_and_can_be_written_down() -> None:
    assert Change.model_validate_json(WORD.model_dump_json()) == WORD
    with pytest.raises(ValidationError):
        WORD.size = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    "values", [{"kind": "smell"}, {"size": 0}, {"size": 5}, {"variant": 3}, {"region": ""}]
)
def test_only_the_planned_kinds_sizes_and_variants(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Change.model_validate(WORD.model_dump() | values)


def test_a_checker_is_told_nothing_about_the_change() -> None:
    assert set(Pair.model_fields) == {"id", "product_id", "reference", "picture"}


def test_the_truth_about_an_unchanged_pair() -> None:
    empty = dict.fromkeys(
        ("share_of_reference", "share_of_whole", "changed_area", "box_area", "letter_height")
    )
    assert not truth(change=None, clear=False, **empty).sham
    assert truth(change=SHAM, clear=False).sham


def test_what_is_never_a_clear_change() -> None:
    for change in (
        None,
        SHAM,
        WORD.model_copy(update={"size": 1}),
        Change(kind="logo", size=2, variant=1, region="mark", seed=7),
        Change(kind="colour", size=2, variant=1, region="base", seed=7),
        Change(kind="shape", size=2, variant=1, region="pack", seed=7),
    ):
        with pytest.raises(ValidationError, match="clear"):
            truth(change=change)
    for kind in ("logo", "colour", "shape"):
        assert truth(change=Change(kind=kind, size=3, variant=2, region="x", seed=7)).clear
