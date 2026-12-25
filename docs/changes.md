# The known changes

To know how small a change a checker can catch, the size of the change has to be known. So the packs
are changed on purpose: always one thing, by a known amount, with an exact map of what differs. The
code is in `render/change.py` and the modules that it calls.

## Four kinds, four sizes

| Size | Words | Logo | Main colour | Shape |
|---|---|---|---|---|
| 1 | one letter or figure | shifted by 5% of the pack's width | ΔE00 3 | 2% taller |
| 2 | one word | mirrored, or squeezed to 78% of its width | ΔE00 6 | 4% taller |
| 3 | one line | replaced by another brand name | ΔE00 10 | 8% taller |
| 4 | all marked lines of the front | removed | ΔE00 20 | 16% taller |

Each size is made in two variants, so there are 32 changed pictures of a product. The seed 20261223
decides which letter, word, line, direction and colour it is. The two variants of a removed logo and
of a stretch are the same change, seen from two cameras.

A change can only count as **clear** from size 2 for words, and from size 3 for the other kinds. It also
has to pass the limits on what is visible in [renderer.md](renderer.md), and the capitals of a changed
word have to be at least 20 pixels tall in the picture. Smaller changes are kept and scored apart.

## Rules

- **New words are nonsense**, made from the kind of letters that were there: a capital for a capital, a
  vowel for a vowel, a figure for a figure. A letter never becomes one that a reader could take for the
  old one, such as O and Q. A list of rude words is kept as hashes and none of them is ever printed.
- A word or a line counts as changed if at least three quarters of its letters are new.
- **Colours** are measured as CIEDE2000 on the label itself, before any light falls on it. The change is
  within 0.3 of its target. Print on the main colour keeps its own. The colour changes wherever the
  pack has it, also on a cap.
- **A sham** goes through all the steps of a change and puts everything back. It may differ from the
  original by 2 levels of 255 at most. Each product has two, one with its words and one with its logo.
- Nothing may change outside the map. This is checked for each change as it is made, and drawing stops
  if it fails.
- The name of a picture is a hash of the product, its marks, the change, the shot and the version of the
  renderer. An old picture can't be taken for a new one.

## Invented packs

Their labels are drawings, so the drawing is changed: other letters in the same font, set as wide as
before, another fill, a moved or missing group. The map is what differs between the two drawings.

## Scanned packs

A scan has only one flat picture of its label. For all 42 packs we marked by hand where the words, their
letters, the logo and a plain patch of the main colour are. The marks are in `render/regions`. They
hold places, sizes and the words themselves, and no pictures.

- **A letter is replaced by a copy of another letter from the same label**, so print and wear match. It is
  only taken from print of the same size and look. Letters that touch, or that are paler than the rest,
  aren't copied.
- **What is removed is filled from the background beside it**, with the same grain. Light that the old
  print scattered into its surroundings goes with it. Stripes, dots and the edges of coloured areas go
  on behind it where they are marked.
- Outlines and shadows beneath letters can't be copied one by one. They are drawn anew.
- The texture of a round pack is stretched here and there. New letters are stretched alike.
- A replaced logo is the brand name of an invented product, in the main ink of the old one.

The scans may not be passed on in a changed form. They are changed on the machine that draws them, stay
in a folder that git ignores, and leave only numbers behind.

## What to keep in mind

- **Not every word is marked.** Tiny, blurred, torn or arched lines and lettering on photographs are left
  out, because a change there would look like a fault. "All marked lines" is most of the lettering on
  most packs, but not on all.
- Some packs have no line of several words that is large enough. There a line is one word, and size 3
  changes as much as size 2.
- Where the maker's badge can't be lifted cleanly, a smaller piece of lettering stands in for the logo.
- On one development pack the badge hides the edge of a picture. Nobody knows what is behind it, so the
  plain colour goes on down to where the badge ended.
- A stretch changes the whole pack, with its label. It doesn't look like another label on the same pack.
