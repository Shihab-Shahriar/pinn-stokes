# How far does the NeMO framework go for unequal spheres? (branch `polydisperse`, 2026-11-22)

**Short answer.** The hierarchy (self → exact-label two-body net → moments n-body pair correction, RPY beyond the
switch distance) carries over to unequal spheres with one model per stage and the size ratio as an input.
Accuracy is essentially independent of the ratio over everything that could be measured on the laptop:

- two-body: ≤ 0.13 % up to ratio 10 and ≤ 0.42 % at ratio 20 (gaps ≥ 0.1 small radii), against the exact solution;
- n-body: 2.0–3.1 % (φ = 0.1) and 4.3–5.6 % (φ = 0.2) total error for ratios 1–4, the same as the monodisperse
  control (2.6 / 4.4 %), and 1.3–4.7 % at ratios 6 and 8, which the model never saw in training.

What limits the ratio is not the learned operator but the reference solver (cost ∝ ratio⁴ per large sphere), and
the gap convention: near-contact accuracy is only established for gaps ≥ 0.1 of the *smaller* radius.

Everything is in units of the smallest radius, μ = 1. Error metric: `‖S(M_op − M)S‖_F / ‖SMS‖_F` with
`S_i = [√(6π a_i), √(8π a_i³)]`, so every particle's self block is the identity and small and large spheres weigh
the same.

## 1. What had to change

| piece | monodisperse NeMO | here |
|---|---|---|
| exact pair truth | Jeffrey–Onishi series, λ = 1 | same series for general λ (`src/poly/exact_two_sphere_poly.py`, K = 400, near-contact singular parts summed in closed form) |
| MFS truth | one template | `HetMFS` (`src/poly/mfs_het.py`): node count ∝ a², one template per radius bin. A single scaled template loses accuracy quickly (ratio 4, gap 0.5: 2e-2; ratio 10: 1.7e-1); with radius-following resolution the error is ratio-independent (4e-3 at gap 0.1, 2e-5 at 0.5) |
| two-body net | 4 distance features → 10 coefficients | inputs (s = r/ā, β = (a_s − a_t)/(a_s + a_t)) → 11 coefficients (5 self, 6 cross; the TR and RT corners differ once the spheres differ); reciprocity by evaluating one trunk at ±β |
| n-body pair model | band moments of neighbour centres about the pair midpoint | lengths in ā = (a_t + a_s)/2; bands in the **surface-shifted** distance (|x_k − mid| − a_k)/ā + 1; neighbour weights 2q/(1+q) and 2q³/(1+q³), q = a_k/ā; β as input plus swap-odd invariants; separate TR/RT bases; block = B·σσᵀ/(6π) |

No per-particle diagonal (self-block) model was built; all n-body numbers below are pair correction only.

## 2. Two-body stage vs the exact solution

Worst error over each range, % (cross block relative / self block over |M0| / energy norm of the 12×12).

| model | params | ratios | gap 0.02–0.1 | gap ≥ 0.1 |
|---|---|---|---|---|
| `2b_L1_h64x3` (control) | 9.4k | 1 | ≤ 0.07 | ≤ 0.07 |
| `2b_L4_h32x2` | 1.6k | ≤ 4 | 0.94 | ≤ 0.22 |
| `2b_L4_h64x3` | 9.4k | ≤ 3 / 4 | ≤ 0.2 / 0.63 | ≤ 0.13 |
| `2b_L10_h128x3` | 35k | ≤ 6 / 10 | ≤ 0.19 / 0.46 | ≤ 0.07 / 0.14–0.27 |
| `2b_L20_g0.1_h128x3` | 35k | ≤ 10 / 20 | not trained | ≤ 0.13 / 0.42 |

The error is largest at the edge of the trained ratio range and needs a larger net than the 1.5k-parameter
monodisperse one (β is a second input). Beyond ratio ~10 near contact the series truth itself is only good to
~1e-3 (K-convergence), so tighter claims there are not supported.

## 3. N-body stage

Training data `data/poly_v1`: 1,129 configurations (random boxes φ 0.05–0.2 and grown clusters, bidisperse and
log-uniform radii, ratios 1, 1.5, 2, 3, 4, P = 12–32, gaps ≥ 0.1 small radii), 204k pairs — 50× fewer pairs than the
monodisperse cache, and only 3k of them at ratio 4. Model `nb_sat13` (73k parameters), residual relative to
`2b_L4_h64x3`, pair and neighbour cutoff 8 ā.

### 3a. Held-out boxes, ratios 1–4 (fine truth, 3 configurations per cell), total error %

| ratio | sizes | φ | P | RPY | 2-body | 2-body + n-body |
|---|---|---|---|---|---|---|
| 1 | — | 0.1 / 0.2 | 48 | 11.2 / 20.4 | 8.1 / 16.0 | **2.6 / 4.4** |
| 1.5 | bi | 0.1 / 0.2 | 48 | 10.7 / 20.5 | 7.6 / 15.9 | **2.7 / 4.7** |
| 1.5 | cont | 0.1 / 0.2 | 48 | 11.0 / 20.2 | 7.8 / 15.7 | **2.7 / 4.5** |
| 2 | bi | 0.1 / 0.2 | 40 | 11.4 / 20.9 | 7.7 / 15.7 | **2.9 / 5.0** |
| 2 | cont | 0.1 / 0.2 | 40 | 11.4 / 20.7 | 7.9 / 15.8 | **2.7 / 4.3** |
| 3 | bi | 0.1 / 0.2 | 32 | 10.6 / 18.6 | 6.9 / 12.7 | **3.1 / 4.8** |
| 3 | cont | 0.1 / 0.2 | 32 | 11.9 / 21.3 | 8.0 / 15.4 | **3.0 / 4.6** |
| 4 | bi | 0.1 / 0.2 | 24 | 10.0 / 19.8 | 6.3 / 13.4 | **2.0 / 5.6** |
| 4 | cont | 0.1 / 0.2 | 24 | 11.6 / 20.3 | 7.4 / 14.3 | **2.6 / 4.5** |

A second training seed agrees within 0.05 points. The rows of the small species are somewhat worse than those of
the large one at ratio ≥ 3 (ratio 4, φ = 0.2: 5.1–6.2 % vs 4.0–4.1 %).

### 3b. Beyond the training range: ratios 6 and 8

Truth from a coarser solver (59 nodes per unit sphere; isolated-pair error ≤ 0.6 % at gap 0.3, measured against the
exact solution at ratio 8), boxes with gaps ≥ 0.3 small radii, two-body base `2b_L10_h128x3`. Ratio 4 is the
control. Total error %, φ = 0.1 / 0.2.

| ratio | sizes | P | RPY | 2-body | + n-body (trained ≤ 4) | + n-body (trained ≤ 2) |
|---|---|---|---|---|---|---|
| 4 | bi | 24 | 8.6 / 14.2 | 5.1 / 9.3 | 1.9 / 3.8 | 2.0 / 3.9 |
| 4 | cont | 24 | 8.4 / 15.6 | 5.4 / 10.9 | 2.0 / 3.3 | 2.1 / 3.5 |
| 6 | bi | 24 | 7.0 / 12.1 | 4.1 / 7.8 | 1.5 / 3.2 | 1.6 / 3.3 |
| 6 | cont | 24 | 8.5 / 15.5 | 5.3 / 10.5 | 2.3 / 4.0 | 2.5 / 4.2 |
| 8 | bi | 20 | 6.9 / 12.6 | 4.6 / 6.7 | 1.3 / 3.7 | 1.3 / 3.8 |
| 8 | cont | 20 | 7.0 / 14.9 | 4.3 / 9.7 | 1.9 / 4.7 | 2.0 / 4.9 |

The model extrapolates in ratio: trained on ≤ 2 it is within 0.2 points of the model trained on ≤ 4 at ratio 8.
The first sign of strain is on the small species at ratio 8 and φ = 0.2, where the correction removes less of the
two-body residual (small rows 6.3 → 4.5 % bidisperse, 9.2 → 5.7 % continuous; large rows 7.4 → 2.0 and 10.1 → 3.8).

### 3c. Which changes matter (total error %, fine test set)

| variant | ratio 1, φ 0.2 | ratio 2 bi, φ 0.2 | ratio 4 cont, φ 0.2 | ratio 8 cont, φ 0.2 |
|---|---|---|---|---|
| adopted (2q/(1+q) and 2q³/(1+q³) weights, β) | 4.4 | 5.0 | 4.5 | 4.7 |
| q³-type weight only | 5.0 | 5.4 | 5.0 | 5.0 |
| no β input | 4.3 | 5.1 | 4.6 | 4.8 |
| neighbour count only (weight 1) | 5.3 | 7.1 | 6.4 | 6.5 |
| trained on ratio 1 only | 4.5 | 14.9 | 16.0 | 10.1 |

Size-weighted neighbour moments are the essential change (a model that only counts neighbours loses about two
points); the β input is nearly free to drop. A monodisperse-trained model does not transfer (its two weight
channels are identical in training, so it never learns to tell them apart) — some unequal data is required, but
ratios ≤ 2 are enough.

## 4. Limits and what was not done

- **Ratio.** Verified to 8 for the n-body stage and 20 for the two-body stage. The n-body limit is the truth
  solver: the largest template that fits this laptop is ratio 4 at full resolution and ratio 8 at quarter
  resolution.
- **Gaps.** Everything is for gaps ≥ 0.1 of the smaller radius (≥ 0.3 at ratios 6–8). Seen from a large sphere
  that is a very thin gap, so "ratio-independent" holds for this convention only.
- **Small systems.** P = 20–48, so the uncorrected far field beyond 8 ā, which dominates at large N in the
  monodisperse study, is barely present. Lengths scale with ā per pair, so a small–small pair next to a large
  sphere switches to RPY at 8 small radii; this is included in the numbers above but grows with N.
- **Data.** 204k training pairs; the n-body errors are data-limited (validation residual left: 21 % at ratio 1,
  32 % at ratio 4) rather than at an architectural floor.
- **Not built:** the per-particle diagonal correction, operator classes (`apply`), GPU kernels, far-field treecode
  with per-particle radii, SPD checks.
- Ratio 6–8 truths are good to ~0.5 %, so differences below that in §3b are not meaningful.

## 5. Reproduce

```bash
export PYTHONPATH=$PWD TORCH_COMPILE_DISABLE=1
python experiments/poly/train_2b_poly.py --lam-max 4 --hidden 64 --depth 3            # 2b_L4_h64x3
python experiments/poly/train_2b_poly.py --lam-max 10 --hidden 128 --depth 3          # 2b_L10_h128x3
python src/poly/dataset.py --plan test --out data/poly_v1_test --seed0 777
python src/poly/dataset.py --plan train --out data/poly_v1 --max-rounds 40 --time-budget 10800
POLY_TEMPLATE_CPU=1 python src/poly/dataset.py --plan hi --out data/poly_v1_hi --seed0 888 --n0 59 --gap 0.3 --lam-max 8
python experiments/poly/nbody_poly.py cache --two-body experiments/runs_poly/2b_L4_h64x3 --out data/poly_v1_cache.npz
python experiments/poly/nbody_poly.py train --name sat13
python experiments/poly/nbody_poly.py eval --two-body experiments/runs_poly/2b_L4_h64x3 --models sat13
python experiments/poly/nbody_poly.py eval --data data/poly_v1_hi --two-body experiments/runs_poly/2b_L10_h128x3 --models sat13
pytest tests/test_poly.py
```

Logs and result tables: `experiments/runs_poly/logs/`, `experiments/runs_poly/eval_{test,hi}.json`. The training
set here is 1.85 rounds of the plan (the generator was interrupted once and stopped on its time budget, 16 of the
24 ratio-4 items of round 2 missing).
