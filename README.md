# Still Your Product

When a labelled product is shown from a new angle in new light, how small a change can an automatic check catch without holding back faithful pictures?

Picture tools can move a product into a new scene and quietly change it on the way: a letter on the label, the colour, the shape. This project draws products untouched or with one known change, and measures what a checker finds and what it misses.

**In development.** There are no results yet.

## What is here so far

- `products/products.json`: 48 scanned products, 16 for development and 32 for the final test. No brand is in both parts.
- `products/exclusions.json`: the 291 other items that were looked at, each with the reason it was left out.
- `sources.lock`: the size and SHA-256 of every download and of both lists.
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

The code is under [Apache-2.0](LICENSE). The scans are under CC BY 4.0.
