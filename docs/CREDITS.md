# Credits

## Scanned products

The 48 scans come from [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
by Google Research, Copyright 2020 Google LLC, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `products/products.json` has a credit line
and a link for each one. The scans themselves are not in this repository.

What this project changes: it draws the scans under new angles and light, and makes known edits to
their labels, colours and shapes. Google has no part in those changes.

Brand names and pack artwork belong to their owners. They are named only to say which scan was used.
None of these companies, nor Google, is connected with this project or endorses it.

## How the 48 were chosen

We looked at the front thumbnail of all 339 items in four categories (Bottles and Cans and Cups,
Consumer Goods, Media Cases, Board Games), then at the full texture of 88 of them. A chosen item has
a readable label, a logo and a rigid shape, and shows no person, face or body part, not even in a
small drawing. Cartoon animals are allowed. No brand has more than four products.

The other 291 are in `products/exclusions.json`, each with one reason:

| Reason | Items | Meaning |
|---|---|---|
| `person` | 79 | A person, face or body part appears, drawn or photographed, or a character that looks like one |
| `no_label` | 50 | No printed front label to test: bowls, toys, tools |
| `duplicate` | 18 | A second scan of an item in the list, or nearly the same pack |
| `shape` | 13 | Not a box, bottle, jar, can or tube |
| `intimate` | 7 | Intimate or sexual health goods |
| `medicine` | 3 | Medicines. Food supplements are allowed |
| `spare` | 121 | Not needed: the brand had enough products, or the pack was a weaker choice |

`spare` doesn't mean suitable. Most of those were seen only as a small front picture, so a person
could be on another side. Look at the full texture before using one.

## How they were split

16 products are for development and 32 for the final test. All products of a brand are in the same
part. A script picks the parts from a fixed seed, with one condition: a shape that two or more brands
have must appear in both.

Limits of this choice:

- 36 of the 48 are boxes. The one can is in development and both tubes are in the test, so results
  for those two shapes can't be compared between the parts.
- The brand is the one that sells the pack. Four Office Depot cartridges in development are made for
  HP, Canon and Dell printers and print those names, and Dell's own cartridges are in the test.
- The items were chosen by eye by an AI assistant. Nobody else has checked the choice yet.

## Related work

- [ID-Sim](https://arxiv.org/abs/2604.05039), by Julia Chae, Nicholas Kolkin, Jui-Hsien Wang, Richard
  Zhang, Sara Beery and Cusuh Ham, measured how similarity scores react to graded changes under new
  angles, light and backgrounds.
- [Mind-the-Glitch](https://arxiv.org/abs/2509.21989), by Abdelrahman Eldesokey, Aleksandar Cvejic,
  Bernard Ghanem and Peter Wonka, tested the detection of edits of known size across two pictures of
  the same subject.

The terms of every source are in [the data terms](DATA_TERMS.md).
