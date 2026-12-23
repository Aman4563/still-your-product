# The renderer

Draws a product from any allowed camera, untouched or with one known change. The code is in `render/`.

## Two parts

- **The picture** comes from an engine. Blender runs as a separate program in its own environment, and
  gets its work as files. This project never imports it.
- **The answers for scoring** come from a small exact calculation in `render/render.py`, the same for
  every engine: the mask of the pack, the map of the visible change, the visible share and the letter
  height. A checker must never see them.

The tests use a third, simple engine with flat shading. It needs no other program.

## A shot

| Part | Values |
|---|---|
| Picture | 1024 × 1024 |
| Turn and tilt | -30° to 30°, and 0° to 20° |
| Height of the pack | 45% to 75% of the picture |
| Light | two studio lamps, or one of four measured surroundings from Poly Haven |
| Backdrop | a grey sweep, or one of four table tops in front of a grey wall |
| JPEG quality | 70 to 95 |

The reference picture is taken from straight ahead, with the studio lamps and the grey sweep. The
seed 20261223 decides the other shots. The light is exposed for the front of the pack, and keeps its
colour: a warm room makes a warm picture.

A pack that is much wider than tall would not fit at 45% of the height. It is moved away until it fills
92% of the width, so it comes out less tall. In development
this happens to one product, the carton of twelve Fresca cans.

## What counts as visible

- A bit of the label is visible if it is in the picture, nothing covers it, and it is seen at under 60°.
- The visible share is measured twice: against the whole change, all the way round the pack, and against
  the part that the reference picture shows. A colour change goes all the way round, so its whole share
  is about a third at most on a round pack.
- **Two limits**, fixed on 24 December 2026, before any checker existed. At least 80% of the part
  that the reference picture shows must be visible. And the visible change must cover at least 1% of
  the pack's area in the picture. A change that misses the 1% isn't called clear. Both shares are
  recorded and will be published for every changed picture.
- When the shape changes, the map covers the whole pack, before and after.
- The camera is always set by the unchanged pack. A stretched pack comes out taller instead of being
  moved away.
- The letter height is recorded for every shot, small or not. The engine leaves nothing out.

## What the packs leave out

- An invented box shows no text on its back or its base. No shot shows them.
- Glass is drawn as a shiny solid colour, without seeing through it.
- Bottles all have one kind of neck, and tubes one kind of cap.
