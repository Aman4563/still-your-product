"""What is marked on a scanned label is refused if it contradicts itself."""

from typing import Any

import pytest
from pydantic import ValidationError

from render.marks import Glyph, MarkedColour, MarkedLine, MarkedLogo, Marks, Under

FACE = MarkedColour(colour=(200, 180, 40), near=10, far=30)
SHADOW = (Under(colour=(40, 40, 40), grow=2, right=3, down=3),)


def line(text: str = "ab c", **other: Any) -> MarkedLine:
    signs = text.replace(" ", "")
    fields: dict[str, Any] = {
        "text": text,
        "print": "name",
        "cap": 30,
        "contrast": 40,
        "letters": tuple(Glyph(c, 20 * i, 50, 0, 15, 30, 0) for i, c in enumerate(signs)),
        "cuts": tuple(((20 * i - 3, 10), (20 * i - 3, 60)) for i in range(len(signs) + 1)),
    }
    return MarkedLine(**(fields | other))


def marks(*lines: MarkedLine) -> Marks:
    corners = ((0, 0), (90, 0), (90, 90))
    logo = MarkedLogo(outline=corners, room=corners, contrast=30)
    return Marks(wide=300, tall=400, lines=lines, logo=logo, base=FACE)


def test_a_line_has_one_letter_for_each_sign_and_one_more_cut() -> None:
    whole = line()
    assert [glyph.char for glyph in whole.letters] == ["a", "b", "c"]
    with pytest.raises(ValidationError, match="differ from its text"):
        line(letters=whole.letters[:2])
    with pytest.raises(ValidationError, match="differ from its text"):
        line(letters=(whole.letters[1], whole.letters[0], whole.letters[2]))
    with pytest.raises(ValidationError, match="one more cut"):
        line(cuts=whole.cuts[:3])


def test_only_cuts_between_two_letters_can_run_through_ink() -> None:
    assert line(fused=(1, 2)).fused == (1, 2)
    for cut in (0, 3):
        with pytest.raises(ValidationError, match="between two letters"):
            line(fused=(cut,))


def test_a_worn_letter_is_one_of_the_line() -> None:
    assert line(worn=(0, 2)).worn == (0, 2)
    for letter in (-1, 3):
        with pytest.raises(ValidationError, match="worn"):
            line(worn=(letter,))


def test_what_is_beneath_letters_needs_the_colour_of_the_letters() -> None:
    assert line(face=FACE, under=SHADOW).under == SHADOW
    for part in ({"face": FACE}, {"under": SHADOW}):
        with pytest.raises(ValidationError, match="neither"):
            line(**part)


def test_scattered_light_is_known_only_for_print_on_plain_ground() -> None:
    glow = (0.1, 0, 0.2, 0.3, 0.1, 0)
    assert line(glow=glow).glow == glow
    with pytest.raises(ValidationError, match="glow"):
        line(face=FACE, under=SHADOW, glow=glow)
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        line(glow=(0, 0, 1.2, 0, 0, 0))
    # Taking off more light than that would leave less of the letters than of what surrounds them.
    for much in ((0.3, 0.2, 0.2, 0, 0, 0), (0, 0, 0, 0.7, 0, 0)):
        with pytest.raises(ValidationError, match="scatter"):
            line(glow=much)


def test_lines_of_one_print_can_share_their_letters() -> None:
    plain, shaded = line(), line("cab", face=FACE, under=SHADOW)
    assert len(marks(plain, line("cab")).lines) == 2
    assert len(marks(plain, shaded.model_copy(update={"print": "claim"})).lines) == 2
    # A letter that is lifted with its shadow would bring it along to a line that has none.
    with pytest.raises(ValidationError, match="beneath"):
        marks(plain, shaded)
