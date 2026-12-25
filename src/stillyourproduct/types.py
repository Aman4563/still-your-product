"""One known change to a product, a pair of pictures, and the true answer about the pair."""

from typing import Literal

from pydantic import Field, model_validator

from stillyourproduct.products import Model, Text

Kind = Literal["text", "logo", "colour", "shape"]
Size = Literal[1, 2, 3, 4]
Variant = Literal[1, 2]

CLEAR_FROM: dict[Kind, Size] = {"text": 2, "logo": 3, "colour": 3, "shape": 3}
"""The smallest size of each kind that can count as a clear change. docs/changes.md lists them."""


class Change(Model):
    """One change to a product. The same values always give the same change."""

    kind: Kind
    size: Size
    """From the smallest, 1, to the largest, 4."""
    variant: Variant
    """Each size is made in two ways."""
    region: Text
    """The part that is changed. For text, the line, then the word, then the letter, from 0."""
    seed: int
    sham: bool = False
    """Go through the same steps but put back what was there."""


class Pair(Model):
    """Everything that a checker is given."""

    id: Text
    product_id: Text
    reference: Text
    """Path of the reference picture."""
    picture: Text
    """Path of the picture to judge."""


class Truth(Model):
    """What a scorer knows about a pair. Kept apart from the pictures: a checker never sees it."""

    pair_id: Text
    change: Change | None
    share_of_reference: float | None = Field(ge=0, le=1)
    """How much of the change can be seen, of the part that the reference picture shows."""
    share_of_whole: float | None = Field(ge=0, le=1)
    """The same, of the whole change, all the way round the pack."""
    changed_area: float | None = Field(ge=0, le=1)
    """What differs, as a share of the pack's area in the picture."""
    box_area: float | None = Field(ge=0, le=1)
    """The same for the boxes around changed words or a logo."""
    letter_height: float | None = Field(ge=0)
    """Of a capital in the changed words, in pixels."""
    clear: bool
    """Whether missing this change counts as a mistake."""

    @property
    def sham(self) -> bool:
        return self.change is not None and self.change.sham

    @model_validator(mode="after")
    def _only_real_changes_are_clear(self) -> "Truth":
        change = self.change
        if self.clear and (change is None or change.sham or change.size < CLEAR_FROM[change.kind]):
            raise ValueError("an unchanged picture or a small change can't be a clear change")
        return self
