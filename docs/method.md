# Choosing the renderer and reading the labels

A picture can come from one of two renderers, a path tracer or a raster engine, both in Blender and
run as a separate program. A one-off trial drew five development packs, six shots each, timed both
engines and checked that the labels could still be read. Everything a scorer is handed — the mask, the
map of the change, the shares and the letter height — is worked out by the exact calculation in
`render/render.py`, not read from the picture, so it is the same whichever engine draws.

## The engine

The raster engine is used. On the machine it was tried on it drew a shot in about one second and held
under 2 GB, so a full run of about three thousand pictures takes close to an hour. The path tracer
drew the same shots roughly eight times slower and used more memory than a run here can spare, which
would stretch a full run to most of a day. It is kept only for reference.

## Reading a label

Each shot is set beside the bare label texture, seen by the same camera at the same size. On the
quarter of the picture where the texture has the most fine detail — the print — two numbers are taken:

- **Match**: how closely the fine detail of the drawn print follows the texture. 1 is the same.
- **Contrast**: how strong the drawn fine detail is, as a share of the texture's.

## The floors

A set of shots reads well enough when the middle match is at least 0.90 and the middle contrast at
least 0.70. Separately, any single shot whose match falls below 0.80 or whose contrast falls below
0.45 is flagged.

These floors were set by looking at the five hardest development packs at full size — the
lowest-contrast shot of each, down to a glossy jar under warm light whose small print still read at a
contrast of 0.54 — not guessed. To drop the whole print below a contrast of 0.70 it would take about
one pixel of blur across the picture, and below 0.45 about one and a half: far more than the soft
edges a good render leaves.

A flagged shot is **shown for a person to look at. It is never quietly accepted and never dropped.**
The middle floors judge a run as a whole; the per-shot flag catches the single bad picture that a good
average would otherwise hide.

## Repeats

Drawn on a graphics card, a picture is not identical from one draw to the next: across three draws of
a shot the differences reach about a dozen levels out of 255, all at the high-contrast edges, while
the rest stays steady and the average difference is well under one level. None of this reaches a
scorer, because the mask, the map, the shares and the letter height are the exact calculation and do
not move. A check that looks for a sham by comparing two fresh draws of the same scene must allow for
this, or work from the exact map instead.
