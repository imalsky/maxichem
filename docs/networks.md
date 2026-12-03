# Networks

Any VULCAN-format network up to 254 species can be read, with these rate laws: one or two Arrhenius terms, falloff,
the Troe factor and efficiencies; at most 3 species on a side. Ten of the 11 networks of VULCAN-JAX
load and run. In a short test of loading and running (4,096 cells from NCHO states, one long dark call, then 20 calls
with J) no cell failed and the element shares moved by at most 4e-11 over the 20 calls; this is not an accuracy test:

| Network | Species | Thermal reactions | Photolysis branches | Notes |
| --- | --- | --- | --- | --- |
| NCHO_photo (default), NCHO_thermo, NCHO_photo_lowT_Jupiter | 69 | 390 | 48 (0 for NCHO_thermo) | |
| NCHO_full_photo | 74 | 416 | 57 | |
| CHO_photo | 41 | 207 | 36 | |
| CHO_photo_lowT | 35 | 149 | 32 | thermal only: its photolysis branches make O_1 and CH2_1, which its thermal part lacks |
| SNCHO_photo_2025 (the sulfur network) | 91 | 532 | 61 | tested against its stored reference and VULCAN-0D (Accuracy) |
| SNCHO_photo | 88 | 513 | 60 | the earlier sulfur network; its tests are superseded |
| SNCHO_DMS_photo_Tsai2024 | 95 | 536 | 64 | |
| SNCHO_photo_C3 | 92 | 524 | 60 | one duplicate reaction |
| TiSNCHO_photo | 96 | 541 | 65 | refused: the NASA-9 fit of TiH is unsound below 1000 K; also three duplicate reactions |

On SNCHO_photo_2025 every case of the parity check against the stored reference passes.

The reader refuses a reaction whose atoms do not balance, a reaction no heading gives a law, an unknown heading and a
NASA-9 file whose two ranges do not meet at 1000 K (api.md). A duplicate reaction (the same species on both sides) is
kept, and the rates add, as in VULCAN; the reader lists the duplicates in `net.duplicates`.
