# Still Your Product

When a labelled product is shown from a new angle in new light, how small a change can an automatic check catch without holding back faithful pictures?

Picture tools can move a product into a new scene and quietly change it on the way: a letter on the label, the colour, the shape. This project draws products untouched or with one known change, and measures what a checker finds and what it misses.

**In development.** There are no results yet.

## What is here so far

- `products/products.json`: 42 scanned products, 14 for development and 28 for the final test. No brand is in both parts.
- `products/invented`: 24 invented products, 8 for development and 16 for the final test. Each label is an SVG with its colour, pictures, brand mark, name and small text in separate layers. Only one of the 8 is a box, as the seed decided, so boxes in development come mostly from the scanned packs.
- `products/exclusions.json`: the 297 other items that were looked at, each with the reason it was left out.
- `sources.lock`: the size and SHA-256 of every download, list, label and font.
- [The renderer](docs/renderer.md): how a shot is drawn, what counts as a visible change, and what the packs leave out.
- [The known changes](docs/changes.md): a word, the logo, the main colour or the shape, in four sizes, with an exact map of what differs.
- `render/regions`: where the words, the logo and the main colour of each scan are. Places and words only, no pictures.
- [Method](docs/method.md): the choice of engine, and how a label is checked for being readable.
- [Data terms](docs/DATA_TERMS.md) and [credits](docs/CREDITS.md), including the limits of this choice.

The scans show real brands, so no picture of them is in this repository. No brand is connected with this project or endorses it.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run python scripts/fetch.py   # downloads about 0.5 GB of scans into .cache/scans
```

Before you commit, turn on the checks with `git config core.hooksPath .githooks`. They need [gitleaks](https://github.com/gitleaks/gitleaks).

The code is under [Apache-2.0](LICENSE). The scans and the invented labels are under CC BY 4.0. The fonts are under the SIL Open Font License.
