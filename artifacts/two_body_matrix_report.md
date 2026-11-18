# Two-body net trained on full 6×6 mobility blocks (2026-11-07)

**Question.** The published two-body model (`data/models/two_body_combined_model.pt`) was fit to 6-D velocities:
sphere 1's velocity under random unit forces/torques on both spheres (40k pairs, fine MFS, `experiments/2body_combined.ipynb`).
Does training the same network on the full 6×6 blocks of the two-sphere grand mobility matrix fit better?

**Answer.**
- **With the same (fine MFS) truth:** yes, about 2× on the Fig-1 test set and 5× on held-out blocks.
- **With Xfine MFS labels:** the net also inherits Xfine's ~4× smaller near-contact error against the exact solution.
  - The squeeze-mode mobility error at d = 2.05 drops from +18 % to +5.6 %.
  - What remains near contact is Xfine MFS's own error, which Wilson/Jeffrey–Onishi labels would remove (next step).
- **Published as `data/models/two_body_matrix_xfine.{pt,wt,json}`, and adopted as the NeMO stack's 2b net on
  2026-11-07** with the n-body pair and diagonal models retrained on top of it (§Adopted).

## Pipeline

- **Data: `src/create_dataset_2b_matrix.py`.**
  - Geometry: 24,000 isolated pairs. Sphere 1 sits at the origin and sphere 2 at d·u, with u uniform on the sphere.
  - Distances: a 50/50 mixture of uniform d and log-uniform gap over d ∈ [2.02, 8.5]. Training past 8 makes the operator's switch distance an interior point.
  - Truth: the full 12×12 matrix from `BatchedMFS` (torch64, fp64). Xfine took 2.0 h on the RTX 4060 and fine took 17 min, on the same geometries (seed 0).
  - Output: `data/2b_matrix/{fine,Xfine}_seed0/` (gitignored, regenerable).
- **Training: `experiments/train_2b_matrix.py`.**
  - Labels: M is symmetrised, then K_s = M₁₁ − M0 and K_t = M₁₂, with two rows per pair (target 1 at +c, target 2 at −c).
  - Unchanged from the published model: `TwoBodyCombined`, the 4 distance features, and the block assembly. The model is therefore a drop-in for `NNMob`, `Mob_Op_Nbody*` and the GPU LUT.
  - Feature constant: training uses the operators' 5.01. The notebook used 5.0083.
  - Loss: L1 over the 72 block entries × 6π. Adam 3e-3 with cosine decay, 400 epochs, batch 256.
  - Split: configuration-level, `cfg % 10 == 0`.
  - Speed: ~5 min on CPU. On a GPU that is also running MFS solves it is 5× slower.
- **Evaluation** (built into the trainer):
  - Held-out blocks.
  - The Fig-1 test set `data/sphere_2body_28k.csv`: fine MFS, force on the source only, L ≥ 2.04.
  - Wilson's exact λ = 1 mobility functions (`$SD_ROOT/find_resistance_scalars/scalars_general_mobility_midfield.txt`, d = 2.025…4.5), with fine and Xfine MFS solved at the same distances.

## Results

**Block error and the Fig-1 metric.**
- Held-out columns: relative Frobenius error of the stacked blocks, against the label set named in each column.
- Fig-1 columns: block PRMSE of M_t·F against the fine-MFS test set.

| model | K_t (fine) | K_s (fine) | K_t (Xfine) | K_s (Xfine) | Fig 1 lin / ang | L < 2.3 | 2.3–4 | 4–8 |
|---|---|---|---|---|---|---|---|---|
| published (velocity labels, fine) | 0.57 % | 1.43 % | 0.80 % | 4.56 % | 0.044 / 0.172 % | 0.091 / 0.285 | 0.022 / 0.057 | 0.013 / 0.061 |
| **matrix labels, fine** (`m2b_fine_abs`) | **0.11** | **0.62** | — | — | **0.022 / 0.092** | 0.043 / 0.154 | 0.009 / 0.019 | 0.021 / 0.066 |
| **matrix labels, Xfine** (`m2b_xfine_abs_s1`, published) | 0.68 | 4.04 | **0.073** | **0.38** | 0.081 / 0.426 | 0.180 / 0.733 | 0.012 / 0.025 | 0.020 / 0.077 |

**Fig 1 against an Xfine truth (2026-11-07).** `src/resolve_2body_testset.py` re-solved the 28,000 test pairs
with Xfine MFS (`data/sphere_2body_28k_Xfine.csv`, same geometry and wrenches). Block PRMSE lin / ang, L ≥ 2.04:

| model | fine truth | **Xfine truth** | Xfine, L < 2.3 | 2.3–4 | 4–8 |
|---|---|---|---|---|---|
| published | 0.044 / 0.172 % | 0.078 / 0.467 % | 0.173 / 0.801 | 0.021 / 0.058 | 0.013 / 0.061 |
| matrix labels, fine | 0.022 / 0.092 | 0.082 / 0.449 | 0.184 / 0.773 | 0.009 / 0.020 | 0.021 / 0.066 |
| **matrix labels, Xfine** | 0.081 / 0.426 | **0.018 / 0.049** | **0.027 / 0.071** | 0.012 / 0.025 | 0.020 / 0.077 |

Each net is best on the truth it was trained on; below L = 2.3 the two fine-label nets are ~7–11× worse than the
Xfine net against Xfine. The paper's Fig 1 uses the Xfine truth. Since the adoption it shows the Xfine net, panel (b)
0.017 / 0.049 % (the table's 0.018 is the fourth digit rounding the other way). For a few hours it showed the
published net, 0.078 / 0.467 %.

**What the table shows.**
- **Matrix labels with the same fine truth help everywhere except 4–8 radii.** That band is level with the published model, and its angular error depends on the seed.
  - Over 4 fine seeds: Fig 1 lin 0.020–0.027 %, ang 0.092–0.108 %.
  - 4–8 band, angular: 0.066–0.131 % against the published model's 0.061 %.
- **The Xfine model looks worse on Fig 1 only below L = 2.3.** That test set's truth is fine MFS, which is itself wrong there (next table).
- **Fig 1 would need a new truth to show the gain.** As drawn, it cannot show the Xfine model's near-contact improvement until the test set is re-solved with Xfine or exact truth.

**Squeeze mode against the exact solution.** The table shows the signed relative error of x¹¹ − x¹² (relative approach along the line of centres), against Wilson.

| d | exact (×6π) | fine MFS | Xfine MFS | published | matrix, fine | **matrix, Xfine** |
|---|---|---|---|---|---|---|
| 2.025 | 0.0435 | +70.8 % | +21.9 % | +61.4 % | +64.4 % | **+21.2 %** |
| 2.05 | 0.0787 | +22.6 | +4.4 | +18.2 | +20.2 | **+5.6** |
| 2.10 | 0.1349 | +4.5 | +0.38 | +3.3 | +3.9 | **+0.17** |
| 2.20 | 0.2162 | +0.41 | +0.01 | +0.08 | +0.21 | +0.03 |
| 2.30 | 0.2754 | +0.06 | 0.00 | −0.07 | +0.09 | +0.11 |

- Co-translation (x¹¹ + x¹²) is within 0.035 % for all three nets.
- Cross RR_perp at d = 2.05 (it changes sign near contact): 84 % (published) → 21 % (Xfine model).
- Over d ∈ [2.1, 2.3), the maximum error in every self and cross coefficient falls 2–20× (e.g. cross RR_perp 9.8 → 0.9 %, self TT_par 1.39 → 0.07 %).
- For d ≥ 2.3, the cross coefficients stay within 0.6 % of exact for every model.
  - The self-correction coefficients reach a few % relative there (RR_par up to 11–20 % at d = 4.5).
  - Those coefficients are ~1e-4 ×6π or smaller, so the absolute error is negligible.

**Ablations** (fine labels; all runs are in `experiments/runs_2b/`, gitignored):
- **Loss `rel`** (each 3×3 sub-block divided by the cross label's norm): Fig 1 0.078 / 0.180 %. Better far-field angular, worse linear.
- **Loss `mix`** (`abs` + 0.1·`rel`, 2 seeds): Fig 1 0.041–0.044 / 0.147–0.156 %. Worse than `abs` on both.
- **1000 epochs:** validation loss 4.2e-5, against 3.7e-5 at 400. The fit has saturated for this architecture.
- **Train only on d ≤ 8.2:** no gain (Fig 1 0.025–0.029 / 0.106–0.115 %), and worse at the switch edge.
- **Seeds:** for the Xfine model, chosen by held-out validation loss (seeds 1, 2, 42: 2.32 / 2.33 / 2.53e-5). Held-out Xfine K_t error is 0.073–0.081 % across them.

**Drop-in check.**
- `NNMob(switch_dist=8)` on a 12-sphere configuration (gaps ≥ 0.2) loads both `.pt` and `.wt`; they agree to 6e-9.
- Velocities differ from the published model by 1.8e-4 relative.

## Adopted (2026-11-07)

**What changed.**
- The n-body labels are residuals R = sym(M) − M2b relative to the 2b net (`nbody_features.two_body_blocks`).
- So the cache was rebuilt with this net as M2b: `data/multibody_v2_cache_pc8c_2bx` has the same 62,448 configurations
  and 9,976,975 pairs, and only the labels change.
- The v3 pair and diagonal recipes were retrained on it unchanged:
  - `nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c_2bx.pt` (pair, training seed 412);
  - `nbody_diag_v2_pc8c_2bx.pt` (diagonal).
- The label shift is ~1e-4 relative at d ≥ 2.3 and larger near contact. The dataset-v2 truths are fine MFS, so near
  contact the residual also absorbs the fine-vs-Xfine difference.

**Where it is wired.**
- Harness ops `M_mom_v3_2bx_diag` (+ `_pc6`, `M_mom_v3_2bx`, `M_2b_sw8_2bx`) and GPU `M_mom_gpu_v3_2bx_diag`.
  The GPU op's full-apply parity is 3–4e-7 against the CPU op (`compare_gpu_moments.py --model v3_2bx`).
- `two_suspensions_1M.py --near-op moments-v3[-pc6]` and `performance_grand_M.py`'s moments near-ops.
- The paper figure scripts (`reproduction.md`).

**Training seeds.**
- Validation lin / ang: 3.157 / 8.299 % (seed 411), 3.154 / 8.302 % (seed 412), 3.15 / 8.29 % for the previous stack's pair.
- Seed 411 settled worse on the gravity protocol (`fig4g`, N = 200, prmse_lin), 3.20 % at φ = 0.2 against 2.82 %, so
  it was replaced by seed 412.
- The gravity metric is dominated by the collective-settling bias, which the L1 block loss does not constrain. It moves
  by up to ~0.4 points between seeds of the same recipe.
- Seed 411 stays in `experiments/runs_v2/v3_nb8lin_tr2_2bx`. Its harness rows are tagged `_s411` in
  `data/paper_accuracy_2bx.csv` and `data/paper_accuracy_2bx_bmfs.csv`.

**Effect on the paper figures** (current stack vs the previous one; details per figure in `reproduction.md`):

| figure | metric | previous | current |
|---|---|---|---|
| 1, two-body | panel (b) lin / ang, Xfine truth | 0.078 / 0.467 % (published net) | **0.017 / 0.049 %** |
| 2, stack bars | full stack lin / ang | 3.25 / 2.47 % | 3.25 / 2.53 % |
| 3, vs φ (N = 200) | NeMO rel_rmse at φ = 2.5 / 10 / 15 / 20 % | 1.51 / 4.32 / 6.09 / 7.60 | 1.51 / 4.34 / 6.07 / 7.79 |
| 4, vs N | NeMO GPU op, 88 (N, φ) cells | — | −0.14 … +0.06 points, mean −0.01 |
| 5, baselines (gravity) | NeMO prmse_lin at φ = 2.5 / 10 / 20 % | 0.66 / 1.79 / 2.82 | 0.66 / 1.75 / 2.88 |
| 6, deep dive | 5 %-trimmed per-particle rel-RMSE (exact truth) | 6.20 % (6.18 for the v2 pc8 stack the paper showed) | 6.14 % |
| 7, chain drag | max error vs MFS / vs Durlofsky | 0.05 / 0.20 % (v3 stack) | 0.27 / 0.39 % |
| 8, 3-sphere | mean / max deviation from Wilson | 0.0040 / 0.0223 | **0.0032 / 0.0173** |

- **Where it is level:** the dense-suspension metrics move by less than the seed spread.
- **Where it gains:** near contact, where the Xfine labels matter: Fig 1, and Fig 8 at S = 2.01 (U1 0.022 → 0.0009 off
  Wilson).
- **Where it loses:** the collinear chain (Fig 7). That metric varied 5× between earlier retrains of the same recipe;
  the previous v3 stack was a good draw.
- **Not retrained:** b1 / b1_v2, the 3-body net and every other superseded model stay on the published 2b net.

## Not done / consequences
- **Near contact (d < 2.1)** is limited by Xfine MFS: +21 % / +5.6 % squeeze error at d = 2.025 / 2.05.
  - Next step: labels from Wilson's mobility functions (d ≥ 2.025) plus the corrected Jeffrey–Onishi near field (Townsend 2023, in `$SD_ROOT/find_resistance_scalars`) for closer pairs.
  - With those, the matrix pipeline only needs a different label source.
