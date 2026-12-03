# Results

Measured accuracy, speed and derivative checks.

## Accuracy

Accuracy is judged against VULCAN-0D, misses first. A miss is a stored state where one of 12 gases (H2O, CO, CO2, CH4,
NH3, HCN, C2H2, H, OH, O, H2, N2) differs from VULCAN by more than 0.1 dex above a per-gas floor (1e-10 for the first
seven, 1e-8 for H, OH and O, 1e-6 for H2 and N2); on the sulfur network also H2S, SO2, COS and S2 (floor 1e-10). The
truth data come from VULCAN-0D with corrections to its step
control and the network data (see ../notes.md), run at rtol 5e-4. The domain is 300 to 3000 K, 1e-5 to 100 bar,
metallicity 0.1 to 300 times solar, C/O 0.1 to 2, with and without photolysis.

Results at the default tolerances (rtol 1e-3, atol 1e-25), against the truth made with the current collision limit
(truth_v3); the day-night rows (marked *) were measured against the earlier truth, which differs from it by at most
4e-4 dex on those paths:

| Test | States scored | Misses | Worst error |
| --- | --- | --- | --- |
| NCHO_photo: 131,072 boxes, 0 to 1e8 s, half lit | 6,160,384 | 0 | 0.066 dex |
| NCHO_photo: 1,096 GCM-like paths (recorded forcing and mixing) | 1,326,198 | 0 | 0.004 dex |
| NCHO_photo: 64 paths with photolysis on a one-day cycle, 1,000 calls each (*) | 64,000 | 0 | 0.002 dex |
| SNCHO_photo_2025 (91 species): 986 dark boxes | 46,342 | 0 | 0.030 dex |
| SNCHO_photo_2025: 945 lit boxes | 44,415 | 7, in 1 box | 4.34 dex |
| SNCHO_photo_2025: 350 targeted lit boxes (C/O >= 0.8 at 500-1500 K, below 800 K, metallicity >= 100) | 16,450 | 1 | 0.155 dex |
| SNCHO_photo_2025: 208 GCM-like paths (recorded forcing and mixing) | 245,328 | 0 | 0.007 dex |
| SNCHO_photo_2025: 272 GCM-like paths, 64 of them with a one-day light cycle (*) | 312,000 | 0 | 0.007 dex |

One NCHO box (2973 K, 43 bar) has a call that the guard recomputes and the recovery does not save: its last step of
5.6e7 s moves the element shares by 5.5e-6, above the allowance; its error is 0.0003 dex (../notes.md).

The sulfur boxes use the photolysis rates of a 1-D WASP-39b model on the same network; the paths replay the NCHO paths'
forcing with sulfur added as H2S (S/H 1.41e-5 times the metallicity). Besides the 16 scored gases, C3H5, allene,
propyne, H2CS, CS and CS2 (floor 1e-10) stay within 0.013 dex everywhere.

The two sulfur misses were checked against Radau (rtol 1e-10, atol 1e-30, on the same chemistry as VULCAN-0D):

- The large one is an error in VULCAN-0D. In that box (511 K, 2.6e-3 bar, lit), VULCAN-0D ends with no S2; Radau
  reaches S2 = 2e-6 at 1e8 s, and maxichem is within 0.084 dex of Radau. The same box fails the same way on the earlier
  sulfur network.
- The small one is maxichem's. In a cool, thin, lit box (386 K, 9e-5 bar) S2 is off by 0.155 dex at 1.9e7 s, while
  VULCAN-0D is within 0.001 dex of Radau. A tighter rtol does not change it; atol 1e-30 brings it to 0.002 dex. The
  default stays 1e-25; atol is a setting of every call (gcm.md).

Sulfur species in lit gas below 800 K can grow by many orders of magnitude from tiny seeds, so both codes need a small
absolute tolerance. The sulfur truth uses a VULCAN-0D cutoff of 1e-28 in mole fraction. On the earlier sulfur network,
maxichem with atol 1e-16 missed in 22 of 1,955 boxes, 17 of them by more than 1 dex; this is why the default is 1e-25.

Limits of the sulfur result:

- 118 of the 2,048 boxes and 54 of the 404 targeted boxes have no VULCAN-0D result (stopped at the 2e6-step cap, or
  one forced step at the minimum size), so the table does not score them. Radau solved 54 of them, all from unreacted
  gas: maxichem is within 0.016 dex there. 118 have no reference: 10 unreacted starts whose Radau runs did not finish
  in the time given, and 108 starts that need a VULCAN-0D donor run. The boxes left out are more often lit and cool, so
  the score under-represents the hardest gas.
- Radau on 60 more boxes that VULCAN-0D finished finds maxichem within 0.0021 dex and VULCAN-0D within 0.0011 dex.

The NCHO truth keeps VULCAN-0D's default tolerance: 255 of 256 sampled boxes, rerun with the 1e-28 cutoff, change by at
most 0.003 dex (the other one stopped at the step cap).

The guard recomputed 2 of the 6,160,384 cell-calls of the NCHO boxes, both recovered, and none in the other tests.

## Speed

On an RTX 6000 Ada with no other job, at a GCM-sized batch (1,382,400 cells: the states of 4,096 truth boxes at 1e4 s,
repeated; on the sulfur network the 1,930 accepted boxes of its first 2,048, 1,381,880 cells), with 70-s calls on gas
that changes little between calls (about one step per call). "Lit" replays the boxes' J, so half of the cells are lit:

| Network | Species | atol | us per cell-call, dark / lit |
| --- | --- | --- | --- |
| NCHO_photo | 69 | 1e-25 (default) | 0.354 / 0.349 |
| NCHO_photo | 69 | 1e-16 | 0.346 / 0.349 |
| SNCHO_photo_2025 (sulfur gas from its truth boxes) | 91 | 1e-25 (default) | 0.684 / 0.651 |
| SNCHO_photo_2025 (sulfur gas from its truth boxes) | 91 | 1e-16 | 0.661 / 0.658 |

Gas that changes between calls needs more steps, and atol 1e-25 needs about twice as many as atol 1e-16. This test bed has
the same batch size, with 2,048 truth-box states at 1e4 s (1,930 on the sulfur network). Before each 70-s call, it mixes in 1 % of the gas of the nearest
box in T and P (median 27 K and 0.06 dex away; metallicity and C/O can differ):

| Network | atol | us per cell-call | Steps per call |
| --- | --- | --- | --- |
| NCHO_photo | 1e-25 (default) | 7.49 | 27.2 |
| NCHO_photo | 1e-16 | 3.89 | 13.7 |
| SNCHO_photo_2025 | 1e-25 (default) | 16.9 | 29.0 |
| SNCHO_photo_2025 | 1e-16 | 9.05 | 15.1 |

The timings include the mixing step. atol is an argument of the call.

In coupled snapy runs every species is a passive tracer and the chemistry is called after every dynamics step, over
all cells at once. These runs were dark unless marked, at the default atol, on one RTX 6000 Ada, from a solar-like gas
(with sulfur as H2S, S/H 1.41e-5, on the sulfur network) relaxed by one long call. Medians over the steps:

| Run | Network | Cells | Steps per call | us per cell-call |
| --- | --- | --- | --- | --- |
| Cartesian box, 3 model days, 70 s steps | NCHO_photo | 921,600 | 1.43 | 0.47 |
| Cubed sphere C48x100, 1 model day, 70 s steps | NCHO_photo | 1,382,400 | 1.40 | 0.45 |
| Cubed sphere C64x100, 1 model day, 50 s steps | NCHO_photo | 2,457,600 | 1.32 | 0.42 |
| Cartesian box, the first 100 steps of 70 s | SNCHO_photo_2025 | 921,600 | 1.96 | 1.24 |
| The same, lit (J of a 1-D WASP-39b model's layer nearest in P, times cos z) | SNCHO_photo_2025 | 921,600 | 1.96 | 1.25 |

No cell failed. Real transport sits close to the quiet-gas end of the two benches above.

## Derivatives

The package also holds tangent and adjoint kernels of a call (`ADSolver`). They give the derivatives of the call's
x and h with respect to x, T, P, dt, h, the photolysis rates J, per-cell rate multipliers and the Arrhenius
parameters, with the step sizes frozen or with the step control differentiated. They repeat the call's arithmetic, so
their primal result is bitwise the call's. They take networks up to 96 species with photolysis, the Troe factor and the
collision limit (every VULCAN-JAX network the reader accepts).

`tests/test_ad.py` checks them against finite differences of the call and by dot products between the two
kernels. Every case passes on CHO_photo, NCHO_photo and SNCHO_photo_2025 (on the sulfur network the
branches the check's boxes lack take the J of a 1-D WASP-39b model). In a dark cell, the J tangent at exactly J = 0 is not verified at the default
atol: finite differences cannot resolve it. We infer that it holds only for a tiny, state-dependent range of J. For a
J derivative there, call at a small positive rate (the check uses 1e-8 s^-1, where it passes). There is no independent
reference for these derivatives on the current networks.
