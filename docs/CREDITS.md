# Credits

## Scanned products

The 42 scans come from [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
by Google Research, Copyright 2020 Google LLC, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `products/products.json` has a credit line
and a link for each one. The scans themselves are not in this repository.

What this project changes: it draws the scans under new angles and light, and makes known edits to
their labels, colours and shapes. Google has no part in those changes.

Brand names and pack artwork belong to their owners. They are named only to say which scan was used.
None of these companies, nor Google, is connected with this project or endorses it.

## How the 42 were chosen

We looked at the front thumbnail of all 339 items in four categories (Bottles and Cans and Cups,
Consumer Goods, Media Cases, Board Games), then at the full texture of 110 of them. A chosen item has
a readable label, a logo and a rigid shape. We looked at each chosen texture at about half its size,
and at small photos of places at full size, and saw no person, face or body part. Closer looks ruled
out several packs that had passed a smaller view, so something tiny may still be there. Cartoon
animals are allowed. No brand has more than four products.

The other 297 are in `products/exclusions.json`, each with one reason:

| Reason | Items | Meaning |
|---|---|---|
| `person` | 107 | A person, face or body part appears, drawn or photographed, or a small photo may show one. Logos, icons, smileys and objects with a face count |
| `no_label` | 50 | No printed front label to test: bowls, toys, tools |
| `duplicate` | 46 | A near-duplicate of another of the 339 items, by the rule below |
| `shape` | 13 | Not a box, bottle, jar, can or tube |
| `intimate` | 7 | Intimate or sexual health goods |
| `medicine` | 3 | Medicines. Food supplements are allowed |
| `spare` | 71 | Not needed: the brand had enough products, or the pack was a weaker choice |

**Near-duplicates** are packs of the same brand, the same shape and the same layout that differ only in
flavour, colour, size or model number. A second scan of the same product counts too. One of each group
may stay. Packs that share a brand's style but are different products with different main pictures
aren't near-duplicates.

Where a `person` exclusion rests on a doubt, `products/exclusions.json` says so in a note.

The plan was 48 products. A second look removed six: one that may show people and five
near-duplicates. No spare could replace them: 70 of the 71 belong to two brands that already have four
products, and the last is an open tray, not a closed box, and one more product wouldn't fit the 1 to 2
split.

`spare` doesn't mean suitable. Most of those were seen only as a small front picture, so a person
could be on another side. Look at the full texture before using one.

## How they were split

14 products are for development and 28 for the final test. All products of a brand are in the same
part. A script picks the parts from a fixed seed, with one condition: a shape that two or more brands
have must appear in both.

Limits of this choice:

- 29 of the 42 are boxes. The one can is in development and both tubes are in the test, so results
  for those two shapes can't be compared between the parts.
- Packs of one brand aren't independent: they share a style, so a checker may do well or badly on all of
  them together. Results must be grouped by `brand` in `products/products.json` when their uncertainty
  is worked out. There are 21 brands, so 42 products count for less than 42 separate ones.
- The brand is the one that sells the pack. Some packs also print other names: the Office Depot
  cartridge is made for Dell printers and says so.
- The items were chosen by eye by an AI assistant. Other AI assistants then took a second look at the
  textures, without seeing the earlier answers. No person has checked the choice.

## Related work

- [ID-Sim](https://arxiv.org/abs/2604.05039), by Julia Chae, Nicholas Kolkin, Jui-Hsien Wang, Richard
  Zhang, Sara Beery and Cusuh Ham, measured how similarity scores react to graded changes under new
  angles, light and backgrounds.
- [Mind-the-Glitch](https://arxiv.org/abs/2509.21989), by Abdelrahman Eldesokey, Aleksandar Cvejic,
  Bernard Ghanem and Peter Wonka, tested the detection of edits of known size across two pictures of
  the same subject.

The terms of every source are in [the data terms](DATA_TERMS.md).

## Invented products

The 24 labels in `products/invented` were drawn for this project. To reuse them, credit "Still Your
Product" and link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The people and companies who made the fonts are named in the `OFL.txt` beside each font.
