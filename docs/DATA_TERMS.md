# Data terms

What this project may use, and on what terms. All pages were read on 23 December 2026. The
notices inside the archives were read on 23 and 24 December; `products/products.json` has the day for
each one. The table under "Models and tools" says which file each licence was read in. This is a
record of what the pages say, not legal advice.

## Scanned products

[Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/),
downloaded from the [Fuel library](https://fuel.gazebosim.org/1.0/GoogleResearch/models).

What we read ourselves:

- Google's announcement says the dataset is "licensed under the CC-BY 4.0 License".
- The library lists 1,033 items. Each one's record says "Creative Commons Attribution 4.0
  International".
- Each archive we use carries its own notice: "Copyright 2020 Google LLC", under the same licence.
- [The licence](https://creativecommons.org/licenses/by/4.0/legalcode.txt) asks for credit, a link to
  the licence and a note of any change. It says "Patent and trademark rights are not licensed", and
  that nobody may suggest the licensor endorses them.

What the pages don't say: whether the artwork and trademarks printed on the packs may be reused. Those
belong to other companies, and Google's licence can only cover what Google owns. We also found no terms
of use for the Fuel library itself: the addresses we tried for them don't exist.

So, for this project:

- The scans are used on our own machine to measure a checker. They give numbers only.
- No scan, texture, thumbnail or picture of a branded pack is in this repository. An automatic check
  refuses such files.
- Pictures that we publish show invented products.
- Product names appear only to say which scan was used. No brand is connected with this project or
  endorses it.

[The credits](CREDITS.md) name the source, and `products/products.json` credits each item.

## Invented products

The 24 labels in `products/invented` were drawn for this project on 24 December 2026. They are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The products, companies and addresses on
them don't exist.

- **Fonts.** The font files come unchanged from
  [Google Fonts](https://github.com/google/fonts/tree/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl),
  at commit `ba5b6e57`. All are under the SIL Open Font License 1.1, and each folder holds the licence
  that came with the font.
- **Names.** We searched for every name on 24 December 2026. `products/invented/names.json` says where
  we looked, what was nearest, and which names we dropped after a search. The search was a web search,
  a look at whether seven web addresses are registered, Wikidata, and Open Food Facts for foods. We
  found no company or product with any of the 24 names. We did not search trade mark registers, so this
  is not proof that a name is free.
- **Names dropped early.** For 20 more names, a web address was already registered. We dropped them on
  that alone, without a web search, so they aren't in the file: Mortisan, Brundavo, Zingaloo,
  Popplewhit, Dunmarrow, Sorrelune, Ochrelli, Nerolissa, Orangelune, Glowbrook, Crevado, Fizzelby,
  Zingelby, Limewharf, Almondelle, Velloura, Ochrevale, Pigmentine, Umbrello and Tintorella.
- **Look-alikes.** Whether a label or mark looks like a real brand's was judged by eye, by an AI
  assistant. No image search and no lawyer checked it.
- **Barcodes.** The bars are only a pattern. The last digit below them is wrong on purpose, so the
  number can't belong to a real product.
- **Small text.** Ingredients, food values and directions are made up. Don't rely on them.

## Backdrops and lights

[Poly Haven](https://polyhaven.com/license) says: "Our assets are all licensed as CC0". It asks for no
credit. Two rules cover how files are fetched, not what is done with them:

- The website's terms forbid scraping it without permission.
- The [API's terms](https://github.com/Poly-Haven/Public-API/blob/master/ToS.md) allow any use, and
  want each program to identify itself with its own user agent or referer.

None have been downloaded yet.

## Models and tools

None of these are in this repository. "Card" means the licence stated on the model's own page, read at
the pinned revision. "Licence file" means a file in the authors' code repository. Unless a revision is
given, it was read on the main branch, which can change.

| Item | Terms | Where we read them |
|---|---|---|
| [U2-Netp](https://huggingface.co/BritishWerewolf/U-2-Netp), revision `7112208d` | Apache-2.0 | Card, which says it matches the original. The [original's licence file](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE) is Apache-2.0 |
| [PP-OCRv6 tiny detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx), revision `2ba1506c` | Apache-2.0 | Card |
| [PP-OCRv6 tiny recognition](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx), revision `2612ab37` | Apache-2.0 | Card |
| [DINOv2-small](https://huggingface.co/facebook/dinov2-small), revision `ed25f3a3` | Apache-2.0 | Card and [licence file](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) |
| [BiRefNet lite for the web](https://huggingface.co/wonfy/BiRefNet_lite-ONNX-webgpu), revision `c40eaa22` | MIT | Card and the [original's licence file](https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE). The card warns that DIS5K, part of the training data, restricts commercial use of the dataset |
| [ID-Sim code](https://github.com/JuliaChae/id_sim), revision `c43e06dc` | MIT | Licence file at that revision |
| [ID-Sim weights](https://huggingface.co/chaenayo/id-sim_dinov2_vitb14_cls_patch), revision `bcd3f388` | MIT | Card |
| [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), revision `3d74acf9` | MIT for the code | [Licence file](https://github.com/openai/CLIP/blob/main/LICENSE). The page with the weights names no licence, and puts any deployed use out of scope |
| [NearID](https://huggingface.co/Aleksandar/nearid-siglip2), revision `7f69f4a0` | Apache-2.0 | Card. It runs its own code when loaded |
| [DreamSim 0.2.1](https://pypi.org/project/dreamsim/0.2.1/) | MIT | Package page and [licence file](https://github.com/ssundaram21/dreamsim/blob/main/LICENSE) |
| [LPIPS 0.1.4](https://pypi.org/project/lpips/0.1.4/) | BSD | Package page. The [licence file](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) has two conditions |
| [Blender as a Python module 5.3.1](https://pypi.org/project/bpy/5.3.1/) | GPL-3.0 | Package page only. Blender's own licence page refused our automated request. It is a separate tool, never part of this package |

ID-Sim and DreamSim also download other models when they start. We haven't read the terms of those yet.
