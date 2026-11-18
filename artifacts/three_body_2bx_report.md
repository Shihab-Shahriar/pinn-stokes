# NeMO 3-body summation retrained on the Xfine two-body net (2026-11-11)

The 3-body ("triplet summation", HIGNN-style) baseline is retrained on residuals relative to the current two-body net,
`two_body_matrix_xfine.pt`, scored on the Figure 3 protocol, and drawn again in Figure 3 as "NeMO 3-body".

**Result (N = 200, rel_rmse, mean over 10 seeds):**

| φ | new 3-body | old 3-body | NeMO |
|---|---|---|---|
| 10 % | 6.99 % | 7.68 % | 4.34 % |
| 20 % | 13.25 % | 14.24 % | 7.79 % |

The new 3-body beats the old one at every φ but still sits well above NeMO. Most of the gain comes from the larger
triplet cutoff (8 instead of 6). With the operator held fixed, the base change and the fixed labels are worth
0.07–0.25 points.

## 1. How the old labels were defined

`experiments/3body-latest.ipynb` trained on `data/3b_cross`, written by `src/create_dataset_3b_cross_sphere_only.py`.
That directory exists only in the old checkout, `~/repo/data/3b_cross`, and is now copied to `data/3b_cross`
(gitignored).

**The data.**
- 5 files × 4,000 rows.
- Target t sits at the origin, with a source s and a passive sphere k.
- d_ts and d_tk lie in [2.04, 8.0], drawn from a linearly decaying density (the density at 8 is half that at 2.04).
- d_sk lies in [2.02, 15.6]. Every surface gap is > 0.02.
- A force and a torque of magnitude 6π act on s only.

**Y is the raw velocity.** Y is the target's 6-velocity from a three-sphere MFS solve at **fine** resolution (234
boundary nodes per sphere, GS tol 1e-7). Re-solving 200 rows with BatchedMFS fine reproduces Y to 3e-8, so correct
labels can be rebuilt and no data had to be regenerated. Against Xfine, Y differs by a median of 0.06 % (6-vector,
max 1.7 %).

**The residual was taken in the notebook,** as `Y − two_nn.predict_velocity(X2b, 0, F_s)`:
- the two-body net was the published one, `two_body_combined_model.pt`;
- X2b was built with **dvec = target − source = −s_vec**;
- the median constant was 5.0083.

This is the same convention bug as in `branch1_multibody_pinn.ipynb`. A printed residual row of the notebook is
reproduced to 4e-5 under this convention.

The shipped `3body_cross.pt` embeds a copy of the published net (bit-identical) and reproduces the notebook's validation
metrics to about 1 % (RMSE 0.002062 vs 0.002088 printed).

## 2. Bugs found

1. **Each data file was loaded twice.** The loop runs over every file in the directory, X* and Y*. That gives 40,000
   rows of which 20,000 are unique, and 79 % of the "validation" rows had an exact copy in the training set.
   The old split is rebuilt here from the notebook's seed and file order, checked against a printed validation row.
   Only 824 unique rows never reached the old model's training set. On them the old model scores about the same as on
   the leaky set (RMSE 0.00201 vs 0.00206), so the leak barely inflated its number.
2. **The two-body term in the labels used −s_vec.** L3 is odd in the axis, so the RT/TR blocks of v2b were flipped.
   The labels absorbed a spurious 2 × (RT/TR part of v2b), which is 18× (lin) and 37× (ang) the true residual.
   - Combined with the operator's +s_vec two-body term, the old model's full block gives 38 % / 192 % validation error.
   - This is why `NNMob3B` zeroes the triplet TR block and the angular output ("angular prediction bad",
     "spurious torque coupling"). The old op uses only the TT block, which the bug does not touch.
3. **The two-body median constant was 5.0083, not 5.01.** 5.01 is the operator's value and the one the Xfine net was
   trained with.

**Fixing bug 1 changes the epoch count.** De-duplication halves the batches per epoch (125 → 62). The script therefore
runs 700 epochs, which matches the notebook's optimizer-step count (43,750 → 43,400) and its per-row exposure. At 350
epochs the model is under-trained:
- validation lin is 1.67–1.98 % over seeds 411–413, against 1.37–1.48 % at 700;
- its angular correction is worse than none.

The old labels on de-duplicated rows at 700 epochs reproduce the shipped model (unseen-row lin 1.53 % vs 1.50 %),
which confirms the equivalence.

**Found but not fixed:** `NNMob3B` does not divide the triplet velocity by μ. This has no effect at μ = 1 (all
harness runs).

## 3. Retraining

`experiments/train_3body_cross.py` → `data/models/3body_cross_2bx.pt` + `.json` sidecar.

**What is unchanged:** the features (17 columns, the same centring constants, asserted against `NNMob3B`), the net
(11→64→128→64→128→10, SiLU), the triplet basis with TR tied to RT, and the recipe apart from the epochs: Adam 1e-3,
cosine, MSE, batch 256, seed 411.

**Labels:** `Y − nbody_features.two_body_velocity(two_body_matrix_xfine.pt, +s_vec, median 5.01)` on CPU in fp32, which
is the operator path.

**Split:** 80/20 over the unique rows (16,000 / 4,000). The validation set contains all 824 rows the old model never
saw, so both models are scored on common unseen rows. The `.pt` embeds the Xfine net and the centring constants, and
`3body_cross.pt` is untouched.

**Validation**, as relative L2 over the set (%):
- **old** model rows use the published 2b net;
- **new** model rows use the Xfine 2b net;
- the 2-body-only rows apply no triplet correction.

| model (2b term, block) | lin, 824 common unseen rows | ang, 824 common unseen rows | lin, new val (4000) | ang, new val (4000) |
|---|---|---|---|---|
| published 2b only | 2.04 | 5.43 | 1.98 | 5.01 |
| Xfine 2b only | 2.04 | 5.48 | 1.98 | 5.06 |
| old, notebook convention (−s_vec, full block) | 1.50 | 4.34 | 1.50* | 3.94* |
| old, operator convention (+s_vec, full block) | 38.43 | 190.43 | 38.48* | 192.23* |
| old, as `M_3b_sw8` uses it (+s_vec, TT only) | 1.55 | 5.43 | 1.58* | 5.01* |
| **new, full block** | **1.38** | **4.19** | **1.37** | **3.77** |
| **new, TT only (as `M_3b_sw8_2bx`)** | **1.44** | 5.48 | **1.46** | 5.06 |

\* The old model trained on about 96 % of these rows.

**Seed and budget checks**, all at 700 epochs (new-val lin, full / TT):
- Xfine base, seeds 412 and 413: 1.48 / 1.52 and 1.45 / 1.50, so seed noise is about 0.1 point.
- Published base with the fixed labels: 1.43 / 1.51.
- The base change is therefore neutral at the triplet level.

### The summation and the k-independent part of the labels

The label is three-sphere truth minus the base net. It therefore contains a piece that does not depend on k:
δ = Y2_fine(t, s) − v2b_NN(t, s), from the truth resolution and the net's own fit error. The operator adds that piece
once per neighbour, up to 62 of them at φ = 0.2.

δ was measured with two-sphere fine MFS solves on all 20,000 training geometries (median, relative to the two-body
velocity):

| quantity | lin | ang |
|---|---|---|
| genuine three-body effect Y3 − Y2 | 0.37 % | 0.92 % |
| δ, published net | 0.012 % | 0.051 % |
| δ, Xfine net | 0.013 % | 0.039 % |

So the Xfine base does not enlarge the leak. For far neighbours (d_tk and d_sk > 6), however, the mean genuine angular
effect is only 0.71× the mean |δ_ang| for the Xfine net (1.19× for the published net). On those rows ‖δ‖ is 0.98 of
the whole angular label. This is why a summed angular term is
fragile; see `_full` below.

## 4. Harness op and triplet cutoff

- `M_3b_sw8_2bx` (plotted):
  - Xfine 2b net to 8 radii, RPY beyond;
  - the new triplet model, with triplets for every ordered (s, k) within **8** radii of the target;
  - the old op's usage, i.e. the TT block only.
- **Cutoff 8:**
  - the training data cover d_ts and d_tk up to 8 (27 % of rows have d_ts in [6, 8], 7 % both d_ts and d_tk), and every corrected (t, s) pair
    then has the NN two-body base its labels are relative to (asserted: cutoff ≤ switch_dist);
  - it matches the 8-radius range of the 2-body and NeMO terms, as the Figure 3 caption states.
- **Diagnostics**, evaluated but not drawn:
  - `M_3b_sw8_2bx_tc6`: triplets ≤ 6, i.e. exactly `M_3b_sw8`'s operator with only the model and base changed;
  - `M_3b_sw8_2bx_full`: the block as trained (TR = RT, angular kept).
- **Code changes:** `src/mob_op_3body.py` gained `full_block=False` (default unchanged), a shared `triplet_block`, and
  asserts. `M_3b_sw8` reproduces its CSV row exactly (18.1488 % at φ = 0.2, seed 123).

## 5. Figure 3 protocol, N = 200 (rel_rmse %, mean ± std over seeds 123–132)

`data/paper_accuracy_v2.csv` was backed up first (`data/paper_accuracy_v2.csv.bak_pre3b2bx_20261111`). The run added
240 rows only (`--skip-done`), and the file minus those rows is byte-identical to the backup.

| φ | RPY | NeMO 2-body | **NeMO 3-body (new)** | NeMO | old 3-body, M_3b_sw8 (ref.) |
|---|---|---|---|---|---|
| 2.5 % | 4.13 ± 0.42 | 2.55 ± 0.25 | 2.11 ± 0.21 | 1.51 ± 0.14 | 2.23 ± 0.24 |
| 5 % | 7.22 ± 1.24 | 5.13 ± 0.86 | 3.86 ± 0.62 | 2.59 ± 0.40 | 4.21 ± 0.68 |
| 7.5 % | 9.94 ± 1.56 | 7.61 ± 1.32 | 5.56 ± 1.11 | 3.74 ± 0.71 | 6.05 ± 1.16 |
| 10 % | 12.77 ± 1.98 | 10.13 ± 1.70 | 6.99 ± 1.02 | 4.34 ± 0.80 | 7.68 ± 1.18 |
| 12.5 % | 16.04 ± 3.52 | 13.22 ± 2.95 | 8.74 ± 1.65 | 5.41 ± 1.10 | 9.75 ± 2.04 |
| 15 % | 18.76 ± 4.01 | 15.71 ± 3.29 | 10.11 ± 2.10 | 6.07 ± 1.35 | 11.14 ± 2.34 |
| 17.5 % | 22.25 ± 5.25 | 18.92 ± 4.43 | 11.82 ± 2.56 | 7.42 ± 2.08 | 13.06 ± 3.02 |
| 20 % | 24.63 ± 5.45 | 21.07 ± 4.60 | 13.25 ± 2.79 | 7.79 ± 1.97 | 14.24 ± 3.20 |

Operator ops: RPY = `M_rpy`, NeMO 2-body = `M_2b_sw8_2bx`, new 3-body = `M_3b_sw8_2bx`, NeMO = `M_mom_v3_2bx_diag`.

**Decomposition** of the change from the old op (rel_rmse; lin / ang in brackets, at φ = 20 %):

| φ | old: TT, tc 6 | new: TT, tc 6 | new: TT, tc 8 (plotted) | new: full block, tc 8 |
|---|---|---|---|---|
| 2.5 % | 2.23 | 2.16 | 2.11 | 2.17 |
| 10 % | 7.68 | 7.47 | 6.99 | 6.67 |
| 20 % | 14.24 (13.82 / 17.69) | 14.14 (13.69 / 17.66) | 13.25 (12.62 / 17.66) | 12.06 (11.58 / 15.67) |

**Reading the decomposition:**
- **Base change and fixed labels**, operator held fixed: −0.07 to −0.25 points.
- **Cutoff 6 → 8:** −0.05 to −1.0 points, growing with φ.
- **TT-only usage:** the angular error equals the 2-body one, 17.66 % at 20 %.
- **Full block:** better in total for φ ≥ 7.5 %. Its angular error is worse than 2-body at φ ≤ 10 % (1.85 vs 1.44 at
  2.5 %) and better above (15.67 vs 17.66 at 20 %).
- **The 350-epoch model** (smoke test, one case: φ = 20 %, seed 123): its full block gave 57 % angular error.

**Wall time per apply at N = 200**, single process and one torch thread, fig3 seed 123:

| op | φ = 10 % | φ = 20 % |
|---|---|---|
| NeMO | 2.6 s | 2.5 s |
| NeMO 2-body | 2.4 s | 2.1 s |
| RPY | 2.7 s | 2.7 s |
| old 3-body (tc 6) | 3.1 s | 3.9 s |
| new tc 6 | 3.1 s | 3.9 s |
| **new 3-body (tc 8)** | **5.0 s** | **8.7 s** |

**Why tc 8 costs more.** Triplets per apply rise from 0.07 M to 0.32 M at φ = 10 % and from 0.21 M to 0.84 M at
φ = 20 % (tc 6 → 8). Every NNMob* CPU operator is a Python-loop reference implementation, so these numbers only
compare costs relative to each other.

The harness's `wall_s` was recorded with 8 parallel workers: new 3-body 4.1–14.7 s, NeMO 3.2–3.4 s.

## 6. Figure

`figures/fig3_phi_acc.py` adds a fifth series:
- `M_3b_sw8_2bx`, labelled "NeMO 3-body";
- colour Tol wine `#882255`, solid line, triangle marker, placed after "NeMO 2-body" in the legend, as in the
  pre-2026-10-11 figure;
- the other four series are unchanged.

**Colour check:** `#882255` has a worst CVD ΔE of 15.0 and a worst normal-vision ΔE of 16.4 against each of the other
four (the dataviz validator), with contrast 8.7:1. The seaborn-deep purple fails against the blue (ΔE 1.9 under
protan).

`--stack v3` now draws `M_3b_sw8`. The output is `figures/fig3_phi_acc.pdf`, which makes `~/nemo/figs/fig3_phi_acc.pdf`
stale.

**The paper's caption no longer covers the figure.** The caption of `fig:grand_accuracy_density`
(`sections/03-experiments.tex`) does not mention the NeMO 3-body curve. The next paragraph already describes the
method. Its sentence "all many-body corrections act on pairs within 8 particle radii" holds for the triplets
(cutoff 8).

## 7. Open points

- **`M_3b_sw8_2bx_full` scores better than the plotted op:** −1.2 points at φ = 20 %, at the cost of worse angular
  accuracy at low φ. The like-for-like TT usage is plotted. To switch, change `M_3b_sw8_2bx` to `M_3b_sw8_2bx_full` in
  `STACKS["2bx"]`.
- **The full block is fragile in a sum over neighbours.** It was catastrophic at 350 epochs and is mixed at 700. On
  far-neighbour rows δ is as large as the whole angular label, so this usage is not robust.
- **The labels mix resolutions:** fine truth minus a net trained on Xfine. Removing the mismatch would need either
  - regenerating `3b_cross` at Xfine (estimated 1.6 h with torch64 on this GPU, from 200 rows in 58 s), or
  - HIGNN-style labels Y3 − Y2 from MFS at one resolution.

  Neither was done. The measured δ is no larger than with the published base.
- **The rows the old model never saw are reconstructed** from the CUDA `randperm` and the old directory's file order,
  checked against one printed validation row. One printed residual block in the notebook comes from a slightly
  different session state (the same rows exist in the data at another permutation position).
- **Single training seed.** Seed noise at 700 epochs is about 0.1 point of validation lin. Its effect on Figure 3 was
  not measured.
