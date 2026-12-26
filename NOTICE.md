# Attribution and scope

This CPU launcher was written and tested using Codex and delegated AI workers. The implementation includes code adapted from the [Vesuvius Challenge Villa project](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna), especially `cyl_sdf_volume_ext.cpp` and the CPU sparse pool behavior. See [Villa's MIT notice](LICENSE.villa). The separately fetched Villa source remains unmodified. This repository is independent of Villa and does not imply endorsement or human review.

The launcher uses third-party Python packages under their own licenses, including [libigl Python bindings](https://github.com/libigl/libigl-python-bindings) and [PyTorch](https://pytorch.org/). The package ships source and verification metadata only. No compiler, headers, wheels or other binaries are included.

## Data

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge. PHerc. 211, reconstruction 20250821151803, native pitch 9.362 µm. The example uses the public Lasagna predictions and the corresponding centerline, with bounded metadata, an axis-derived starting tube and computed shell geometry. See [the fixture description](FIXTURE.md) for inputs and processing.

The [data terms](https://scrollprize.org/data#licenses), including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless otherwise indicated, are separate from the software license. Use the example only for permitted noncommercial work and retain credit and modification information with permitted derivatives. The public example click and motivation come from Jon Marrs's [Villa issue 3069](https://github.com/ScrollPrize/villa/issues/3069). The example does not read or display ink or use a winning surface to fit the shells.

