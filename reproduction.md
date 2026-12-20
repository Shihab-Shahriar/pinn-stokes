# Reproducing the paper figures

All commands run from the repo root. Models ship in `data/models/` (git-tracked).
Accuracy runs want `TORCH_COMPILE_DISABLE=1`; performance runs (Fig 11/12) keep compile ON.
Figures 10, 13 not written up here yet.

**Current stack (2026-11-07).** NeMO in Figures 1–8 is the matrix-trained Xfine two-body net
(`two_body_matrix_xfine.pt`/`.wt`) with the v3 pair model and learned diagonal retrained on residuals relative to it
(`nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c_2bx` (seed 412) + `nbody_diag_v2_pc8c_2bx`; harness ops `M_mom_v3_2bx_diag`,
GPU `M_mom_gpu_v3_2bx_diag`; `artifacts/two_body_matrix_report.md` §Adopted). Before, it was the published 2b net with
`nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c` + `nbody_diag_v2_pc8c` (`M_mom_v3_nb8lin_tr2_pc8c_diag`). Those rows stay in the
CSVs, and every figure script takes a switch back to it (named in each section).

## Figure 1 — two-body terms against the exact two-sphere functions

**Since 2026-11-15 (afternoon) the paper includes `figs/fig1_two_body_exact.pdf`** (replaced `figs/fig1_two_body_acc.pdf`,
removed from the paper's `figs/`). CPU, a few seconds:

```sh
python figures/fig1_two_body_exact.py             # -> figures/fig1_two_body_exact.{pdf,csv} (+ .png preview)
```

Two panels over L = 2.01–8 (log axis in the gap L − 2): (a) the cross block m_t^(2), (b) the self correction m_s^(2)
scored against the full exact self mobility m^(1) + m_s^(2). Each curve is the PRMSE for randomly oriented unit forces
and torques, computed exactly from the 6x6 blocks (||ΔK[rows]||_F / ||K_ref[rows]||_F): all six components (solid),
translational (dashed), rotational (dotted). Series: RPY (blue), the current net `two_body_mlp32_exact.pt` evaluated
in fp32 as the operators run it (orange), and the exact functions on the GPU table layout (16,384 intervals over
[0, 8.01], fp32, linear; grey, all components only). Truth: `src/exact_two_sphere.network_coefficients`. Max PRMSE (%),
all / translational / rotational:

| gap range | learned, cross | learned, self | table, cross |
|---|---|---|---|
| 0.01–0.02 (below training) | 0.65 / 0.18 / 2.3 | 1.2 / 0.72 / 1.8 | 5e-4 |
| 0.02–0.1 | 0.073 / 0.026 / 0.25 | 0.19 / 0.16 / 0.25 | 1.5e-4 |
| 0.1–0.5 | 0.034 / 0.031 / 0.077 | 0.032 / 0.015 / 0.05 | 2.6e-5 |
| 0.5–6 | 0.081 / 0.081 / 0.31 | 0.02 / 0.017 / 0.027 | 1.7e-5 |

RPY: 15 / 13 / 25 % (cross) and 18 / 15 / 24 % (self) at gaps 0.02–0.1. The fp32 vs fp64 evaluation of the net differs
by ≤ 1.3e-4 % PRMSE. Ported from the paper checkout's `tmps/two_body_series/plot_velocity_error.py` (the figure under
"model_error_velocity.png" in its `two_body_exact.md`); the one change is (b)'s all-components curve, normalised by the full
exact self mobility instead of |m^(1)|.

### Previous Figure 1 (`figures/fig1_two_body_acc.py`, the 28k MFS pair set; kept for the record)

Paper include until 2026-11-15 `figs/fig1_two_body_acc.pdf` (replaced `figs/rpy_4.eps`, drawn by `experiments/2body_sphere.ipynb`,
on 2026-10-15). Warp-free, ~1 min on the laptop CPU:

```sh
python figures/fig1_two_body_acc.py               # eval + figure (exact truth, current net)
python figures/fig1_two_body_acc.py --plot-only   # re-render from figures/fig1_two_body_acc.csv
python src/resolve_2body_testset.py --acc Xfine   # only for --truth Xfine: ~55 min on the 4060 (torch64)
```

**Since 2026-11-15 (paper figure regenerated that day):** the current stack's two-body net, the exact-label MLP
(`two_body_mlp32_exact.pt`, `--model t32`), against the **exact two-sphere answer** for each test row (`--truth exact`:
the exact cross block of `src/exact_two_sphere.py` at the row's separation applied to the source's wrench, float64;
it agrees with the Xfine truth to 3e-8 beyond L = 3, and Xfine is off it by up to 1 % at L = 2.02–2.06). Panel (b):
**0.016 / 0.051 %** on L ≥ 2.04 (sample-wise median 0.01 %, p90 0.03 %; 0.008–0.068 % over L = 2.04–2.2, flat in L, so
the inset's y-range is now 0–0.085 %). Against the same exact truth the previous Xfine net scores 0.025 / 0.122 %
(up to 0.56 % at L = 2.04–2.2): MFS labels leave a near-contact error that an MFS truth hides. The paragraph below is
the figure of 2026-11-07..15 (`--model 2bx --truth Xfine`).

Evaluates the stack's two-body net of 2026-11-07..15 (`two_body_matrix_xfine.pt`, trained on full 6x6 Xfine blocks;
`--model published` for the original `two_body_combined_model.pt`), its M_t block
(`nbody_features.two_body_blocks`, +s_vec), and the full 6x6 RPY cross block (`grpy_tensors.mu`) on every row of the 28,000-pair test set (source sphere at
`center_xyz`, target at the origin, MFS target velocity). Both panels show the model's training range L ≥ 2.04
(27,959 pairs; the 41 rows below it are extrapolation): (a) sample-wise PRMSE
vs separation for pairs within 4 radii, **linear** axis like the old `rpy_4.eps` (2026-11-06; the log axis used from
2026-10-15 turned the model's ~1e-2 % fit residual, a smooth function of L alone, into a wavy band with cusps at its
sign changes); (b) translational / rotational PRMSE of M_t.

**Truth: Xfine MFS since 2026-11-07.** `data/sphere_2body_28k_Xfine.csv` is `data/sphere_2body_28k.csv` with only
the six velocity columns re-solved by `BatchedMFS` (Xfine, torch64, one right-hand side per pair;
`src/resolve_2body_testset.py`, `--check` reproduces the original fine rows to 1e-7 beyond L = 3). Xfine moves the
truth by a median 0.5 % at L = 2.04–2.1 and < 1e-5 beyond L = 3; fine MFS is off by up to tens of % in the squeeze
mode near contact (`artifacts/two_body_matrix_report.md`). Panel (b), the Xfine net: **0.017 / 0.049 %** (0.018 /
0.058 % with all 28,000 rows; sample-wise median 0.01 %, 9e-4 to 0.2 % at L ≤ 2.5). The published net, trained on
fine-MFS labels, scores 0.078 / 0.467 % here (0.092 / 0.599 % with all rows; up to ~2 % sample-wise at L = 2.04, L < 2.3
block 0.17 / 0.80 %), and 0.044 / 0.171 % against the old fine truth (`--truth fine`). The paper showed the published
net against the Xfine truth for a few hours on 2026-11-07, then the Xfine net once the stack moved to it. The notebooks' 80/20 split
(`torch.randperm` on a CUDA default device, seed 42) is not reproducible in torch 2.6 (`--check-split` shows the
recorded validation row landing elsewhere), so the figure uses the whole dataset and the caption says so; at a
median sample error of 0.02 % the train/validation distinction is immaterial. Beyond ~5.5 radii RPY's sample error
drops below the network's (0.007 vs 0.018 % median at 6-8), which the 4-radius window does not show.

## Figure 2 — progressive accuracy of the learned stack

Needs the dataset-v2 shards in `data/multibody_v2/` (gitignored; truth comes from their stored grand-M).

```sh
TORCH_COMPILE_DISABLE=1 python figures/fig2_nbody_acc.py    # eval + figure
python figures/fig2_nbody_acc.py --plot-only                # re-render from its CSV
```

Out: `figures/fig2_nbody_acc_bars.pdf` (horizontal ablation bars — the paper's Figure 2, copied to
`~/nemo/figs/fig2_nbody_acc_bars.pdf`), the older log-scale arrow chart `figures/fig2_nbody_acc.pdf`,
and per-config errors in `figures/fig2_nbody_acc.csv`.
Stack (2026-11-07): 2-body (Xfine 2b net) → moments **v3** (`nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c_2bx`) → +
`nbody_diag_v2_pc8c_2bx`, with b1 (ℓ=1, `nbody_pinn_b1_v2` on the published 2b net it was trained against) as the
grey reference row. Pooled PRMSE lin / ang (box families): 12.85 / 10.05 → 3.56 / 3.36 → **3.25 / 2.53 %**, b1 6.15 / 5.28.
The previous stack scored 12.83 / 10.03 → 3.55 / 3.27 → 3.25 / 2.47. Configurations from the `data/multibody_v2_cache_pc8c` validation split (the pc8 cache's shard ids predate the
`chain` shards and now point at the wrong shards — the script asserts positions against the shard).

## Figures 3 & 4 — accuracy vs φ (fixed N) and vs N

Needs the MFS truth cache `tmp/nbody_moments_truth/` (1,280 files). Without it, generate first:
`python benchmarks/paper_accuracy_v2.py --exp fig3 fig4 --truth-only` (CUDA GPU; hours on a laptop —
on the cluster use `sbatch --array=0-7 slurm/paper_truth.sbatch`).

```sh
TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig3 fig4 --workers 8 --skip-done
python benchmarks/paper_accuracy_v2.py --summary --figures
```

Rows accumulate in `data/paper_accuracy_v2.csv`.
Out: `figures/paper_v2_fig3_P{200,300}.*`, `figures/paper_v2_fig4_*.*`.
Optional: `--gpu-ops` adds mfs_coarse + the paper's GPU n-body operator (needs CUDA + warp).

The paper-ready Figure 3 (seed-mean PRMSE vs φ at N = 200, ±1 std seed bands as in Fig 4) plots the current stack with
every learned term cut off at 8 radii, and a reduced variant of it (dashed). `--stack v3` draws the previous stack's ops
(`M_2b_sw8`, `M_mom_v3_nb8lin_tr2_pc8c_diag_pc6`, `M_mom_v3_nb8lin_tr2_pc8c_diag`). The 3-body summation `M_3b_sw8` was
dropped from the figure on 2026-10-11; its rows are still in the CSV.

| op | label | what it is |
|---|---|---|
| `M_rpy` | RPY | |
| `M_2b_sw8_2bx` | NeMO 2-body | Xfine 2-body NN to d = 8 |
| `M_mom_v3_2bx_diag_pc6` | NeMO, cutoff 6 | pair correction on d ≤ 6 only; everything else at 8, the `--near-op moments-v3-pc6` timing variant |
| `M_mom_v3_2bx` | (not drawn) NeMO, no diagonal | without the learned diagonal |
| `M_mom_v3_2bx_diag` | NeMO | the full stack |

Seed-mean `rel_rmse` at φ = 2.5 / 10 / 15 / 20 % (2026-11-07): NeMO 1.51 / 4.34 / 6.07 / 7.79 %, cutoff 6 1.73 / 5.29 /
7.64 / 9.43, 2-body 2.55 / 10.13 / 15.71 / 21.07, RPY 4.13 / 12.77 / 18.76 / 24.63. The previous stack's NeMO was 1.51 /
4.32 / 6.09 / 7.60. The two agree within ±0.03 points up to φ = 15 %; the current one is +0.16 / +0.19 at
17.5 / 20 %. The 2-body curve is the same to 0.01, so the gap is the retrained pair model (training-seed spread).

All 80 cells use the current generator (min gap 0.1, centred box) since 2026-10-11. Until then, the 12 cells at
φ ∈ {0.05, 0.1, 0.15, 0.2}, seeds 123–125, were the Dec-2025 generator's (min gap 0.05, uncentred box). Those files
are kept in `tmp/nbody_moments_truth/legacy_gap005/`. On those cells:
- the truths were regenerated with `--truth-only`, 220–380 s each on the 4060;
- every registered op was re-scored, `M_nbody_gpu` in docker;
- the rows of the removed and tagged ablation variants were dropped.

```sh
TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig3 --N 200 \
    --ops M_rpy M_2b_sw8_2bx M_mom_v3_2bx_diag_pc6 M_mom_v3_2bx M_mom_v3_2bx_diag --workers 8 --skip-done
python figures/fig3_phi_acc.py               # -> figures/fig3_phi_acc.pdf (paper: figs/fig3_phi_acc.pdf)
```

The paper's Figure 4 (seed-mean PRMSE vs N, random forcing, N = 20–1000, φ = 2.5/5/10/15 %, one curve per φ) plots
`M_mom_gpu_v3_2bx_diag`, the GPU twin of `M_mom_v3_2bx_diag` (fp32 MLP; full-apply parity 3e-7,
`compare_gpu_moments.py --model v3_2bx`). Until 2026-11-07 it plotted `M_mom_gpu_v3_diag`, the twin of
`M_mom_v3_nb8lin_tr2_pc8c_diag` (`--nemo-op M_mom_gpu_v3_diag`, whose rows also cover the gravity / large-N variants
below). The two agree within −0.14…+0.06 points on all 88 (N, φ) cells, e.g. N = 1000, φ = 15 %: 11.16 vs 11.29 %.
N = 300–1000 use the Broms truths (`artifacts/fig4_large_n_report.md`). The same script also renders RPY
comparisons, gravity forcing (`fig4g`), N up to 10⁴–3×10⁴ and the worst-particle metric. RPY at large N comes from
`M_rpy_gpu` (all-pairs RPY on the GPU, equal to `M_rpy` to 1e-4 points on 560 cells). Both GPU ops need warp,
so they run in docker:

```sh
RUN_LOCAL_DOCKER_ARGS="-e TORCH_COMPILE_DISABLE=1" bash docker/run_local.sh \
    python benchmarks/paper_accuracy_v2.py --exp fig4 --phis 0.025 0.05 0.1 0.15 \
    --N 20 30 40 50 60 70 80 90 100 120 140 160 180 200 300 400 500 600 700 800 900 1000 \
    --gpu-ops --ops M_rpy_gpu M_mom_gpu_v3_2bx_diag --skip-done
python figures/fig4_n_acc.py --forcing random --max-n 1000 --single --nemo-only --linear-x \
    --out figures/fig4_n_acc_random_n1000_nemo_linx   # paper: figs/fig4_n_acc.pdf (other variants: see the docstring)
```

The N = 400, 600, 700, 800, 900 cells (5 seeds, 4 φ; appended to `FIG4_N`) exist so the linear N axis has no gap between
500 and 1000. Their truths are Broms Xfine from the cluster (job 17707043, `NS="400 600 700 800 900"` through a copy of
`slurm/broms_truth.sbatch` with `--gres=gpu:h200:1` and no feature constraint; 3–5 min per φ). All 100 solves reached
CONVERGED_RTOL, and the configurations match `broms_truth.make_case` bit for bit.
The variants tried before settling on this figure (gravity forcing, RPY curves, worst-particle metric, log x) and
their numbers are in `artifacts/fig4_large_n_report.md` §7.

The latest stack is registered as `M_mom_v2_kinf_rc8_pc8c` (chain-fixed pair model) and
`M_mom_v2_kinf_rc8_pc8c_diag` (+ learned diagonal, the headline operator); both load the published
pc8c models and their sidecars directly. The paper-ready Figure 4 (seed-mean PRMSE vs N over the
full 20–200 grid, φ ∈ {0.05, 0.1, 0.15}, shaded ±1 std over the 10 seeds, original layout/palette)
renders from the accumulated CSV to `figures/fig4_diff_sizes.*` plus drop-in copies at the paper's
include name `figures/M_accuracy_nbody_diff_sizes_avg_rel_rmse.*`:

```sh
python figures/fig4_diff_sizes.py            # --no-band for point means only, --phis to change curves
```

For the record, the previously published Figure 4 data (GPU n-body b1 op) stays in
`data/M_accuracy_nbody_diff_sizes.csv`; the new stack is ~1.8–2.4× below it at every φ.

### Large-N extension (N up to 3000, widebvh Broms MFS truth)

Fig 4 extends to N ∈ {300, 500, 1000, 1500, 2000, 2500, 3000} (appended to `FIG4_N`; tapered
seeds, `FIG4_REPEATS`) — N ≤ 2000 batch at the plotted φ ∈ {0.025, 0.05, 0.1, 0.15}, the
1500/2500/3000 batch at all 8 φ. Truth for these cells comes from the widebvh Broms MFS
(`sphere_mfs`: Xfine clouds, degree-7 barycentric treecode over **all** pairs — no `L_cut=25`
truncation — mac 0.3, KSP rtol 1e-10; validated to 1–2e-6 against the legacy truths where `L_cut`
does not bite, and it quantifies the legacy truncation at 3.8e-3 / 4.9e-3 rel-L2 at N=200/300,
φ=0.025). ~27 s per N=2000 solve on an H200. See `artifacts/fig4_large_n_report.md`.

```sh
# truths (GPU node next to a built widebvh sphere_mfs; ~25 min for all 112 cells)
python benchmarks/broms_truth.py --validate     # cross-solver check first
python benchmarks/broms_truth.py                # or: sbatch --array=0-3 slurm/broms_truth.sbatch
# eval (CPU; ~13 core-h for the full large-N set; ~10 min/apply at N=3000) + figure
TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig4 \
    --N 300 500 1000 1500 2000 2500 3000 --ops M_mom_v2_kinf_rc8_pc8c_diag --workers 2 --part --skip-done
python benchmarks/paper_accuracy_v2.py --merge
python figures/fig4_diff_sizes.py --max-n 3000 --out-suffix _large
```

Out: `figures/fig4_diff_sizes_large.*` + `figures/M_accuracy_nbody_diff_sizes_avg_rel_rmse_large.*`
(log-x). The default `fig4_diff_sizes.py` invocation still renders the 20–200 paper figure only.

**N up to 10,000 (2026-09-06):** N ∈ {5000, 7500, 10000} (3 seeds each) at the 4 plotted φ,
random-forcing truths from the same Broms sbatch (`FORCING=random NS="5000 7500 10000"`,
array 0,1,3,5) and evaluated — the *whole* 20–10000 range, for one coherent series — with the
GPU adapter op `M_mom_gpu_pc8c_diag` (~6 min in docker; parity vs the CPU op certified at
N=5000). The `_large` figure now spans 20–10000 with that op:

```sh
TORCH_COMPILE_DISABLE=1 bash docker/run_local.sh python benchmarks/paper_accuracy_v2.py \
    --exp fig4 --ops M_mom_gpu_pc8c_diag --gpu-ops --phis 0.025 0.05 0.1 0.15 --part --skip-done
python benchmarks/paper_accuracy_v2.py --merge
python figures/fig4_diff_sizes.py --exp fig4 --op M_mom_gpu_pc8c_diag --max-n 10000 --out-suffix _large
```

NB: the cluster submit plugin currently rejects `--constraint=amd24` GPU jobs beyond
"instant"-length limits (`BadConstraints`); request the GPU by type instead —
`--gres=gpu:h200:1` with no feature constraint (see `/tmp/broms_h200.sbatch` pattern in the
report).

### Gravity-forcing variant (exp `fig4g`)

Same configurations (identical seeds/positions), uniform wrench `F=(0,0,-9.81), T=0`; truths in
`tmp/nbody_moments_truth/*_grav.npz`; evaluated with the **GPU moments operator** behind the
harness op `M_mom_gpu_pc8c_diag` (pc8c pair+diag `.wt` weights, warp backend, fp16 off, chunked
far-field RPY; matches the CPU op to ≤1e-3 rel_rmse points — spot rows in the CSV). Full grid
20–10000 at the 4 plotted φ = 752 cells, ~5 min of GPU eval in docker (N=10000: 5 s/apply,
4.1 GiB peak VRAM). The N ∈ {5000, 7500, 10000} truths (3 seeds each) are gravity-only and need
`--mem=96G` (N=10000 = 4.86M boundary points; restart-200 Krylov basis ≈ 23 GB):

```sh
# truths (cluster): sbatch --array=0,1,3,5 --export=ALL,FORCING=gravity slurm/broms_truth.sbatch
#   N>=5000 top-up: sbatch --array=0,1,3,5 --mem=96G --time=3:59:00 \
#       --export=ALL,FORCING=gravity,NS="5000 7500 10000" slurm/broms_truth.sbatch
TORCH_COMPILE_DISABLE=1 bash docker/run_local.sh python benchmarks/paper_accuracy_v2.py \
    --exp fig4g --ops M_mom_gpu_pc8c_diag --gpu-ops --phis 0.025 0.05 0.1 0.15 --part --skip-done
python benchmarks/paper_accuracy_v2.py --merge
python figures/fig4_diff_sizes.py --exp fig4g --op M_mom_gpu_pc8c_diag --max-n 10000 --out-suffix _grav
```

Out: `figures/fig4_diff_sizes_grav.*` (+ `..._avg_rel_rmse_grav.*`). Errors are ~2.5–3× below the
random-forcing protocol (the collective settling velocity dominates the normalisation); the
angular block alone is much worse in relative terms (`prmse_ang` ~19–28 % at large N) since
gravity drives only disorder-induced rotations.

## HIGNN baseline on the Fig 3 / Fig 4 protocols (gravity forcing) — accuracy comparison

Third-party baseline: the Pan-group HIGNN toolkit (github.com/Pan-Group-UW-Madison/hignn, their shipped weights),
re-evaluated in plain torch by `src/hignn_ops.py` (`HIGNN_ROOT` points at the checkout; default
`/home/shihab/throwaway/hignn`). HIGNN is translational-only and torque-free, so it is scored on the torque-free
gravity truths (`fig4g`: F = (0,0,-9.81), T = 0, the Fig 4 configurations at φ ∈ {0.025, 0.05, 0.1, 0.15},
N = 20…10000) with the translational metrics `prmse_lin` / `prmse_fluct` (new columns of `compute_error_stats`,
also `err_mean_pct`, `max_rel_lin`). Two ops: `HIGNN_2b` (what their C++/H-matrix engine computes, dense) and
`HIGNN_full` (+ their Python 3-body and self corrections, cutoff 5.0). Write-up: `artifacts/hignn_comparison_report.md`.

```sh
python -m pytest tests/test_hignn_ops.py -q                                       # adapter self-tests (seconds)
python src/hignn_ops.py --case 200 0.1 4423 --variant full --eps3-sweep 3 4 5 6 8  # 3-body cutoff sensitivity
TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig4g --phis 0.025 0.05 0.1 0.15 \
    --ops HIGNN_2b HIGNN_full --gpu-ops --part --skip-done                        # ~15 min on the 4060, all 756 truths
TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig4g --phis 0.025 0.05 0.1 0.15 \
    --N 20 30 40 50 60 70 80 90 100 120 140 160 180 200 300 \
    --ops M_rpy M_2b M_3b M_nbody_b1 M_mom_v2_kinf_rc8_pc8c_diag --workers 6 --part --skip-done   # ~15 min, CPU pool
TORCH_COMPILE_DISABLE=1 bash docker/run_local.sh python benchmarks/paper_accuracy_v2.py --exp fig4g \
    --phis 0.025 0.05 0.1 0.15 --ops M_mom_gpu_pc8c_diag --gpu-ops --part          # headline op with the new columns
python benchmarks/paper_accuracy_v2.py --merge --summary                            # fig4g tables in the summary md
python figures/fig_hignn_compare.py                                                 # figures + artifacts/hignn_comparison_tables.md
# optional: their C++ engine in their CPU Singularity image (cluster), then compare locally
sbatch slurm/hignn_cpp_check.sbatch && rsync h200:pinn-stokes/tmp/hignn_cpp_check.npz tmp/
python benchmarks/hignn_cpp_check.py --compare --out tmp/hignn_cpp_check.npz
```

Out: `figures/fig_hignn_compare_phi[_fluct].*` (Fig-3 style: translational PRMSE vs φ at N = 200 and 300),
`figures/fig_hignn_compare_N[_fluct].*` (Fig-4 style: vs N, one panel per φ), `figures/fig_hignn_compare.csv`,
`artifacts/hignn_comparison_tables.md`.

Result (2026-09-07, translational PRMSE under gravity at N = 200, φ = 0.025 / 0.05 / 0.1 / 0.15): NeMO 0.66 / 1.08 / 1.73 / 2.43 %, HIGNN full 1.01 / 1.93 / 3.74 / 5.47 %, HIGNN 2-body engine 1.23 / 2.20 / 4.22 / 6.24 %, RPY 1.13 / 2.07 / 4.02 / 5.97 % — NeMO 1.5–2.3× (full) and 1.9–2.6× (engine) more accurate; HIGNN's engine sits slightly above RPY and
HIGNN full on top of NeMO 2-body. The gap closes with N under gravity (1.03–1.07× at N ≥ 10 000): the residual is the
collective far-field term that every pairwise far field shares. Details and caveats in the report.

## Baselines figure — NeMO vs RPY, HIGNN and Stokesian Dynamics (gravity, N = 200)

Added to the paper 2026-10-01 as the figure right after Fig 4 (`figs:baseline_comparison`; Figure 5 in that build,
so the paper figures after it shift by one relative to the headings in this file). Translational PRMSE (`prmse_lin`)
vs φ, all 8 volume fractions × 10 seeds, on the `fig4g` gravity truths; NeMO is Fig 3's
`M_mom_v3_2bx_diag` (`--nemo-op M_mom_v3_nb8lin_tr2_pc8c_diag` for the previous stack), HIGNN is `HIGNN_full`, SD is Townsend's SD as shipped, plus `SD_Minf` = the same SD
solve with lubrication turned off (see the SD section in CLAUDE.md, `artifacts/sd_comparison_report.md`). HIGNN at φ = 0.075/0.125/0.175/0.2 was added 2026-10-01 on the
truths `benchmarks/sd_gravity_truth.py` had filled in.

```sh
TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig4g --N 200 --ops M_mom_v3_2bx_diag --workers 4 --skip-done
TORCH_COMPILE_DISABLE=1 python benchmarks/paper_accuracy_v2.py --exp fig4g --N 200 --ops HIGNN_full --gpu-ops --skip-done
python figures/fig_baselines_gravity.py        # -> figures/fig_baselines_gravity.pdf  (paper: figs/fig_baselines_gravity.pdf)
```

Result (φ = 2.5 → 20 %): NeMO 0.66 → 2.88 % (previous stack 0.66 → 2.82), HIGNN 1.01 → 6.90, RPY 1.13 → 7.74, SD
2.16 → 25.2; HIGNN / NeMO 1.5–2.4×, RPY / NeMO 1.7–2.7×, SD / NeMO 3.3–8.7×; SD without lubrication 0.08 → 0.77 % (0.11–0.27× NeMO, but a
dense O(N³) solve).

## Figure 5 — opposing-force KDE deep dive

The paper's Figure 6 (`figs/accuracy_deep_dive_fields_2x2.pdf`). Protocol of `experiments/accuracy_deep_dive.ipynb`:
10× N=300, φ=0.10, seeds 42–51 (seed 42 is also panel (b)), minimum surface gap 0.1, opposing ±y unit forces split at
the box midplane. Until 2026-11-21 the KDE panels used 10× N=250. The operator is the
current stack since 2026-11-07; until then it was the v2 pc8 stack (`nbody_moments_v2_kinf_rc8_pc8` + `nbody_diag_v2_pc8`
on the published 2b net).

**Truth: exact BatchedMFS Xfine (torch64) since 2026-11-07,** cached as
`tmp/nbody_moments_truth_bmfs/uniform_N300_phi0.1_seed*_split.npz` (the N=250 files of the earlier version are kept). With the cache present the run is CPU-only,
~1 min. Without it the script falls back to MobMFSTriton Xfine on the fly (the old protocol, ~1.5 h on the 4060).

```sh
python figures/fig5_deep_dive.py --write-cases tmp/deep_dive_cases          # configurations + forces (10 files)
# on the cluster, cases copied to scratch; ~90 s per N=250 case on an H200, ~4 min on an A100:
sbatch slurm/bmfs_truth.sbatch --forcing split --src <cases> --out <out> --N 300 --seeds 42-51
TORCH_COMPILE_DISABLE=1 python figures/fig5_deep_dive.py    # eval + figure (uses the cached truths)
python figures/fig5_deep_dive.py --plot-only                # re-render from its NPZ
```

The 2026-11-07 truths were solved partly on H200s and partly on A100s (slurm/logs copies in `logs/bmfs_truth_2059*.out`).
`slurm/bmfs_truth.sbatch` sat in `BadConstraints` that night. A copy without `--constraint=amd24` (and with the gres
switched to `a100` for half the jobs) ran.

Out: `figures/fig5_deep_dive.pdf` (+ collected data in `figures/fig5_deep_dive_data.npz`), and a drop-in copy at the
paper's include name `figures/accuracy_deep_dive_fields_2x2.pdf` (authored at 6.5×4.7 in — include at
`width=\columnwidth` with no height override). The run prints the summary number: the 5 %-trimmed mean per-particle
relative RMSE averaged over the 10 configurations.
- Current stack: **6.14 %**.
- On the same exact truth, the v2 pc8 stack of the earlier figure: 6.18 %. Against the old MobMFSTriton truth it was
  6.19 %, so the truth change is immaterial.
- The previous v3 stack: 6.20 %.

## Figure 6 — horizontal line-of-spheres drag (Durlofsky et al. 1987)

15 unit spheres on a line at spacing 4.0, unit force perpendicular to the line; drag
coefficient λ = F/(6πμaU) per sphere. Warp-free, CPU + a few minutes of numpy MFS — runs
natively on the laptop.

```sh
TORCH_COMPILE_DISABLE=1 python figures/fig6_chain_drag.py      # MFS truth + 4 operators + figure (current stack)
python figures/fig6_chain_drag.py --plot-only                  # re-render from its CSV
```

Out: `figures/fig6_chain_drag.{pdf,csv}` + a drop-in copy at the paper's include name
`figures/horizontal_chain_drag_3.pdf`. The defaults are the current stack since 2026-11-07; the paper figure
before that was the v2 pc8c stack (`--two-body-model data/models/two_body_combined_model.pt --moments-model
data/models/nbody_moments_v2_kinf_rc8_pc8c.pt --diag-model data/models/nbody_diag_v2_pc8c.pt`). Truth is `src/mfs.py` at tol 1e-9, recomputed at
both fine and Xfine (they agree to <1e-4 %, and fine reproduces the legacy hard-coded values of
`src/horizontal_chain.py` to 5e-9), errors quoted against Xfine.

λ errors vs MFS (max / mean over the 15 spheres, 2026-09-05):

| curve                                       | max rel % | mean rel % |
|---------------------------------------------|-----------|------------|
| Durlofsky et al. (digitized reference)      | 0.16      | 0.11       |
| 2-body only (switch 6)                      | 0.037     | 0.032      |
| n-body b1 (the published figure's op)       | 0.067     | 0.062      |
| moments pc8**c** + diag (the `_w025` models, see History) | 0.14 | 0.11 |
| — pre-fix moments pc8 + diag, for the record| 1.49      | 1.29       |

Recomputed 2026-11-07 (max / mean rel % vs MFS Xfine; max |deviation from Durlofsky|, which the bottom panel shows):

| stack | vs MFS | vs Durlofsky |
|---|---|---|
| v2 pc8c + diag, published 2b (the plain-recipe published models) | 0.24 / 0.21 | 0.28 |
| v3 pc8c + diag, published 2b (the previous stack) | 0.05 / 0.035 | 0.20 |
| v3 + diag on the Xfine 2b, seed 411 | 0.31 / 0.26 | 0.46 |
| **v3 + diag on the Xfine 2b, seed 412 (current, the figure)** | **0.27 / 0.21** | **0.39** |

The MFS-vs-Durlofsky floor is 0.16 %. The collinear-chain error swings by ~5× between retrains of the same recipe
(the chain family is 1 % of the pairs); the current stack is back at the v2 pc8c level, and the previous v3 stack was a
good draw here.

**Root cause and fix (2026-12-19).** The swings were not training noise on the collinear manifold. At spacing exactly
4.0 every next-nearest pair (d = 8.0, the last corrected distance) has a sphere exactly at its midpoint, where the
neighbour's direction is undefined. `band_moments` gave it the zero vector, so the row had v_a = 0 and a Q_a of trace
−1: no training row looks like that (of the 7.26 M pc8c pairs with d ≥ 4, none has a neighbour at the midpoint; the
closest is 3e-4 away), and the predicted block was arbitrary. Evidence, on the MLP-2b stack of 2026-11-15 (v3 t32 +
diag), which had drawn 1.27 % vs MFS and 1.36 % vs Durlofsky:

- the whole offset came from the d = 8.0 pairs (−0.0230 on the centre sphere's speed in Stokes units, exact residual
  −0.0003); moving the middle sphere of one such pair 1e-6 off the midpoint changed its block by 17–70×;
- with every sphere displaced by 1e-5 the same model gives 0.05–0.14 % (8 seeds), and so does every other moments
  stack (0.03–0.14 %; the pre-chain pc8 models 0.23–0.31 %);
- at spacing 4.001 the error is 0.03 % (the pairs leave the cutoff).

Since 2026-12-19 a neighbour within 1e-6 of the midpoint takes the pair axis, towards the source
(`src/nbody_moments.py` `band_moments`, both moment paths of `src/gpu_nbody_moments.py`,
`tests/test_nbody_moments.py::test_neighbour_at_midpoint_takes_pair_axis`). No model was retrained; random and
jittered configurations are unaffected. The figure and CSV are regenerated with it:

| stack | vs MFS (max / mean) | vs Durlofsky (max) |
|---|---|---|
| **MLP 2b + v3 t32 + diag (current, the figure)** | **0.099 / 0.078** | **0.25** |
| 2-body only | 0.036 / 0.032 | |

Two limits of the rule. The GPU operator's near-pair search is strict (d < 8; the CPU operators use d ≤ 8), so at
spacing exactly 4.0 it leaves the d = 8.0 pairs to RPY and gives 0.03 %; this figure is the CPU operator. And in fp32
a chain in general position has its middle spheres ~1e-6 off the midpoints by rounding, so they get a
rounding-determined direction rather than the axis (0.10 % either way: every unit direction gives a small block; a
zero first moment with an axial Q_a does not, 1.13 %). The encoding still has a direction-dependent limit at the
midpoint; removing it (first- and second-moment weights that vanish there) needs a retrain and was not done.

**History (2026-09-05; the diagnosis below is superseded by the 2026-12-19 entry above):** the original pc8 models regressed here by ~1.3 % — the correction
predicted for the next-nearest pairs at d = 8.0 was spurious, an unconstrained error cliff on
the exactly-collinear manifold, which the uniform/grown/lattice training families never sample
(a 3-sphere probe shows the error collapsing from 0.9 % to 0.28 % under a 0.02-radius transverse
offset of the middle particle). Fixed at the data level: a `chain` family in
`src/create_dataset_multibody_v2.py` (22,528 quasi-1D configs, gaps U[2.1, 8], transverse jitter
σ ∈ {0, 0.02, 0.05, 0.1, 0.3}, triton32 labels validated to 1.4e-6 vs fp64), cache
`data/multibody_v2_cache_pc8c` (10.15 M pairs), and a retrain with the chain family downweighted
to 0.25 (`train_nbody_v2.py --family-weights 1 1 1 0.25` — at full weight the dense Fig 3 tail
paid +0.25…+0.51 pts; at 0.25 the chain fix is intact AND every Fig 3/Fig 4 cell is at-or-better
than the pre-fix models: fig3 mean −0.054, fig4 −0.009, worst single cell +0.002). Published as
`nbody_moments_v2_kinf_rc8_pc8c.pt` + `nbody_diag_v2_pc8c.pt` (diag retrained on the same cache).
Chain-OOD suite (jittered/tighter chains, 3-sphere sweep): `tmp/chain_suite_eval.py`, all
geometries ≤ 0.22 %. Mirror symmetry stays exact to 4e-14.

## Figure 7 — 3-sphere equilateral triangle (Wilson 2013)

Three unit spheres at the vertices of an equilateral triangle of side S (center-to-center,
S ∈ [2.01, 6]); the apex sphere is forced with F = −6π ẑ. Reported vs Wilson's semi-analytic
method \[Wilson 2013\] and Stokesian Dynamics \[Townsend 2017\] (both hard-coded reference
tables from the published figure's script): U1 = apex settling speed, U2/U3 = unforced-sphere
drift components, Ω = unforced-sphere rotation. Warp-free, CPU ops + BatchedMFS truth
(torch64 GMRES — the `src/mfs.py` Gauss–Seidel iteration diverges at the S=2.01 gap of 0.01),
~1 min native on the laptop.

```sh
TORCH_COMPILE_DISABLE=1 python figures/fig7_helen_3body.py    # MFS truth + 4 operators + figure
python figures/fig7_helen_3body.py --plot-only                # re-render from its CSV
```

Out: `figures/fig7_helen_3body.{pdf,csv}` + a drop-in copy at the paper's include name
`figures/helens_3body_comparison_nbody.pdf`. The recomputed MFS (Xfine) confirms
Wilson's values to ~1e-4 for S ≥ 2.1; at S=2.01 the point clouds cannot resolve the 0.01 gap
(fine vs Xfine disagree there), so Wilson is the reference throughout, as in the published
figure.

|deviation| from Wilson (2026-09-07, over the 24 (S, metric) cells / the 20 with S ≥ 2.1):

| curve                                | mean   | max    | mean ≥2.1 | max ≥2.1 |
|--------------------------------------|--------|--------|-----------|----------|
| Stokesian Dynamics                   | 0.0037 | 0.0154 | 0.0035    | 0.0154   |
| 2-body only (switch 6)               | 0.0204 | 0.1250 | 0.0120    | 0.0862   |
| n-body b1 (the published figure's op)| 0.0160 | 0.1122 | 0.0086    | 0.0728   |
| moments pc8c + diag (NeMO v2)        | 0.0066 | 0.0375 | 0.0027    | 0.0185   |
| moments v3 + diag (NeMO v3, 2026-09-14: v2 bands, linear bases, split TR/RT) | 0.0040 | 0.0223 | **0.0012** | 0.0094 |
| 2-body only, Xfine 2b net (switch 6) (2026-11-07) | 0.0200 | 0.1271 | 0.0119 | 0.0873 |
| **NeMO, current stack (v3 + diag on the Xfine 2b net, 2026-11-07)** | **0.0032** | **0.0173** | 0.0016 | 0.0097 |

The published figure's visible artefact — U3 read ~0.117 at S=2.01 against Wilson's 0.005 and
had the wrong shape over the whole sweep — is gone: the new stack tracks Wilson's non-monotone
U3 curve to ≤0.002 for S ≥ 2.1 (26× better than b1 at S=2.1). The learned diagonal is the only
term that moves U1 (the apex velocity is a pure self-block response at N=3) and halves its
near-contact error. The v2 stack's remaining visible gap — Ω at S ≤ 2.5 overpredicted (0.075 vs
0.037 at S=2.01, +36 % at S=2.1, +14 % at S=2.5) — was the pair block's `RT = TR` tying, not the
encoder: Ω here is the base sphere's rotation from the apex force, an RT-block quantity, and v2
wrote the same matrix into both off-diagonal corners. The v3 pair model
(`nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c.pt`, `--v3-model`; the v2 bands, linear bases, class-2 TR
bases, 93 coefficients; `moments_for_nbody.md` §5.4) removes it: Ω error vs MFS Xfine +78/+36/+14/+8/+3/+0.5 %
at S = 2.01/2.1/2.5/3/4/6 → +22/−2/−1/+1/−2/−2 %, on top of Wilson and SD from S = 2.1 outward, and U3 at
S = 2.1 +7.5 % → +3.6 %; U1/U2 unchanged (same diagonal). NeMO v3 is closer to Wilson than SD in
10/24 cells (v2: 10, b1: 8) and beats SD on the mean deviation for S ≥ 2.1 (0.0012 vs 0.0035). The
figure (2026-09-27) carries a single NeMO curve, the v3 stack, next to Wilson and SD; v2 and the others stay in the CSV. What remains is S=2.01 (Ω +22 %, U3 +89 %), which sits
below the training data's minimum gap of 0.05 and is OOD for every learned term.

**Current stack (2026-11-07, the figure's NeMO since; op `nemo` in the CSV, the earlier ones kept).** It beats SD on
the mean deviation over all 24 cells (0.0032 vs 0.0037) and is closer to Wilson than SD in 12/24 cells. The gain is at
S = 2.01: U1 is now 0.0009 off Wilson (0.0223 before), the Xfine 2b net's better near-contact squeeze mode, and Ω
0.0109 (0.0139). For S ≥ 2.1 it is level with the previous stack (mean 0.0016 vs 0.0012, max 0.0097 vs 0.0094).

## Figure 8 — single-drop sedimentation storyboard

Needs warp (GPU operator + treecode), so the simulation runs in the local docker image; ~13 min on
the 4060. Protocol is `experiments/single_drop_sedimentation_executed.ipynb` verbatim (R = 40,
φ = 0.048, seed 42, adaptive RKF45, T = 500) with the moments-pc8 + diagonal stack at switch 8 and
the widebvh far field (fp32 level 3).

```sh
bash docker/run_local.sh python figures/fig8_single_drop.py    # simulate + storyboard
python figures/fig8_single_drop.py --plot-only                 # re-render from its NPZ
python figures/fig8_single_drop.py --compare                   # consistency vs the published run
```

Out: `figures/fig8_single_drop_storyboard.{png,pdf}` (+ drop-in copies at the paper's include name
`figures/single_drop_storyboard_late.*`), data in `figures/fig8_single_drop_data.npz`,
`figures/fig8_consistency.png`. `--compare` parses the published run's statistics out of the
executed notebook; the write-up is `artifacts/fig8_moments_consistency.md`.

## Figure 9 — dynamic 3 falling spheres (Durlofsky et al. 1987, Fig 5)

**Replaced in the paper on 2026-10-15** by the ring sedimentation figure (`figs/ring_sedimentation.pdf`, the
"Ring-like array of spheres" section below); the history here is kept for the record.

Three unit spheres on the x-axis at x = −5, 0, 7, unit gravity F = (0, 0, −1) on each, μ = 1,
classical RK4 on the positions with Δt = 1 for 90 frames × 128 time units (11,520 steps, the
published integrator `benchmarks/rk4-3sphere.py` verbatim — the 2-body and RPY runs reproduce the
published panel trajectories to 1e-7). References are bundled in `data/fig9_rk4_3sphere_refs.npz`:
the MFS run (`MobOpMFS` coarse, same integrator), Stokesian Dynamics (Townsend 2017 code) and the
digitised Durlofsky Fig 5, plus the trajectories behind the published panels (b1 n-body at
switch 6, 2b, RPY). Warp-free, CPU ops; the NeMO run (moments pc8c + diag, switch 8, 24 ms per
apply at N = 3) takes ~8 min native on the laptop, 2b/RPY ~1 min each.

```sh
TORCH_COMPILE_DISABLE=1 python figures/fig9_rk4_3sphere.py --ops nemo 2b rpy   # integrate + figure
python figures/fig9_rk4_3sphere.py --plot-only                                 # re-render
```

Out: the paper panels at their include names `figures/rk4-dynamics.*` (NeMO), `rk4-2b.*`, `rk4-rpy.*`;
the combined `figures/fig9_rk4_3sphere.{pdf,png}` (published b1 trajectory greyed into the NeMO
panel), the deviation diagnostic `figures/fig9_rk4_3sphere_error.png`, trajectories
`figures/fig9_rk4_3sphere_<op>.npy` and metrics `figures/fig9_rk4_3sphere.csv`.

**Result (2026-09-07): the new stack is not better on this test.** Mean over the 3 spheres of
|r − r_ref| (radii), over all 91 frames and over the y > −400 window where the references agree:

| curve                                 | mean vs MFS | max/final vs MFS | mean y>−400 | max y>−400 | mean vs SD | final vs SD |
|---------------------------------------|-------------|------------------|-------------|------------|------------|-------------|
| NeMO (moments pc8c + diag, switch 8)  | 3.27        | 16.1             | 0.226       | 0.602      | 2.87       | 13.2        |
| NeMO b1 (published panel)             | 1.44        | 6.62             | 0.181       | 0.831      | 0.99       | 2.81        |
| 2-body only (switch 6)                | 2.18        | 11.0             | 0.181       | 0.829      | 1.73       | 7.57        |
| RPY                                   | 9.05        | 39.2             | 0.582       | 2.54       | 8.70       | 36.9        |
| SD (Townsend) vs MFS                  | 0.54        | 3.93             | 0.018       | 0.060      | —          | —           |

Visually the NeMO panel tracks the references as well as the published one down to y ≈ −450,
then the rightmost sphere drifts left where every reference (and b1) drifts right.

Why (instantaneous velocity error vs BatchedMFS Xfine on the 91 configurations of the MFS
trajectory, relative L2 over the 3 spheres, mean over frames, y > −400 / y ≤ −400):

| operator                                     | linear            | angular           | max abs. x-velocity error |
|----------------------------------------------|-------------------|-------------------|---------------------------|
| 2-body switch 6 (≡ b1: its correction is <1e-5 here) | 1.00e-3 / 0.89e-3 | 6.9e-3 / 5.8e-3 | 7e-5 / 7e-5           |
| 2-body switch 8 (base swap only)             | **0.56e-3** / 0.84e-3 | 6.9e-3 / 5.7e-3 | 4e-5 / 7e-5           |
| + moments pc8c (switch 8)                    | 0.97e-3 / 0.94e-3 | **2.8e-3** / 5.1e-3 | 4e-5 / 6e-5           |
| + learned diagonal (= NeMO)                  | 1.27e-3 / 1.10e-3 | 2.9e-3 / **4.9e-3** | 6e-5 / 7e-5           |
| RPY                                          | 1.9e-3 / 2.0e-3   | 7.3e-3 / 7.3e-3   | —                         |

- The test is chaotic and dominated by an absolute horizontal-velocity error floor of ~5e-5
  (relative ~1e-3) shared by every learned operator: it integrates to 0.2–0.3 radii by y = −400
  and is then amplified. Below y ≈ −450 the three references disagree by up to 3.9 radii among
  themselves, and operators that differ at the 1e-5 level (b1 vs 2-body) end 5 radii apart, so
  the late-time panel does not rank operators.
- On this dilute geometry (pair distances ≥ 3.3, one neighbour per pair) the true many-body
  residual is ≤ 5e-4 of the velocity, below the ~1e-3 noise floor of the learned corrections: the
  base swap to switch 8 alone is the most accurate operator, the moments term gives back what it
  gained and the diagonal adds a further 0.3e-3. Both corrections do what they were trained for on
  the angular velocities (2.4× better at y > −400), which the figure does not show.
- The published panel's b1 correction is inert here (identical to the 2-body operator to five
  digits): that figure was effectively the 2-body operator with a different chaotic draw.

## Ring-like array of spheres (Jordan & Lockerby 2025) — new multi-sphere validation

A planar regular P-gon of unit spheres at surface separation S, all carrying the same unit force parallel or
perpendicular to the ring plane (Jordan & Lockerby, JCP 520 (2025) 113487, §4.2). The per-sphere response is fixed
by five coefficients (M_∥, M_⊥, M_∘, N_tz, N_zt; Eqs. 59–60) that the paper tabulates exactly (Tables B.9/B.10,
transcribed into `data/ring_array_jordan2025.csv`). Warp-free, CPU ops; the static sweep (P = 3…10 × 8 S,
plus P = 20…200 for the global coefficients, 4 operators) takes ~5 min native; the dynamic runs (truth =
BatchedMFS fine/triton32 on the laptop GPU) ~1 min each. Write-up: `artifacts/ring_array_report.md`.

```sh
TORCH_COMPILE_DISABLE=1 python figures/fig_ring_array.py                     # sweep (accumulates in figures/fig_ring_array.csv)
python figures/fig_ring_array.py --zero-crossing --ops rpy 2b nemo b1_paper  # S* of M_o for P = 7 (exact 1.58 R)
python figures/fig_ring_array.py --plot-only
for P in 4 5 6; do
  TORCH_COMPILE_DISABLE=1 python figures/fig_ring_sedimentation.py --P $P --S 0.5 --ops nemo rpy 2b --truth
done
python figures/fig_ring_sedimentation.py --P 5 --S 0.5 --paper   # paper: figs/ring_sedimentation.pdf (replaces the 3-sphere Fig 10)
```

Out: `figures/fig_ring_array_{A,B,C,err}.*` (A = Fig.-20-style velocity/rotation pattern exact / NeMO / RPY),
`figures/fig_ring_sed_P{4,5,6}_S0.5.*` (storyboards + gap / elongation / rotation vs fall distance).
`figures/fig_ring_sed_P5_S0.5_paper.pdf` is the paper's dynamic-ring figure (2026-10-15, include name
`figs/ring_sedimentation.pdf`, included in `sections/03-experiments.tex` as Fig 10 since 2026-10-15 with labels
`fig_2b_3sphere` and `fig:ring_sedimentation`): (a) the ring at t = 0 and every operator at t = 70 (the last frame all three reach)
with the MFS ring at that time dotted (`plot_paper(magnify=)` is an unadopted exaggerated-arrow variant),
(b) smallest surface gap, (c) centre-of-mass error, (d) shape error (centre of mass removed) vs t.
Paper palette (`fig3_phi_acc.py`), 6.5 in wide, PDF only. End-of-run numbers, P = 5: centre-of-mass error NeMO
0.015 R (0.1 % of the distance fallen), 2-body 0.11 R (1.3 %), RPY 0.40 R (4.3 %); shape error 0.054 / 0.127 /
0.125 R; rotation 14 / 24 / 30 % of the accumulated angle. P = 4 and 6 give the same ordering
(`artifacts/ring_array_report.md` §3).

Result (2026-09-07): near field S ≤ 2 R, mean error RPY → NeMO: M_∥ 3.4 → 0.28 %, M_⊥ 0.6 → 0.18 %, deformation
coefficient M_∘ 57 → 18 % of scale (3 % at P = 4–6, S = 0.5), in-plane rotation N_zt 39 → 19 %. RPY forces
N_tz = −N_zt while the exact values differ by up to 90 %. Dynamic: at S = 0.5 the truth ring pinches to gap 0.1 after
falling 12.8 / 17.7 / 24.9 R (P = 4 / 5 / 6); NeMO 12.1 / 17.0 / 21.6, RPY 6.4 / 9.5 / 16.7, 2-body-only 6.8 / 8.5 /
12.5. Caveats: NeMO's perpendicular rotation N_tz is slightly worse than RPY for S ≥ 0.5 R, and its M_∘ is
under-predicted at S = 1–2 R for P ≥ 7 (zero crossing 2.33 R vs exact 1.58 R vs RPY 1.20 R).

## Figure 10 — component performance (paper Fig 11: `figs/component_pair_kernel.pdf`, `figs/component_far_field.pdf`)

Panel (b), the far field, needs an H200 (`sbatch slurm/h200_v3/fig10b.sbatch`: v3 + diag near op, cutoff 8, fp32
level 3, random unit forces on the φ = 0.1 clouds). Render on the laptop with `python figures/component_performance.py`
→ `figures/component_{pair_kernel,far_field}.pdf`.

Since 2026-10-17 panel (b) reads `data/fig10_far_field_h200_v3_f32l3_run18190792.csv` (job 18190792, nfh-002; the
paper's previous panel was the baseline operator at cutoff 6 in fp64, `data/fig10_far_field.csv`). Its repeat
`data/fig10_far_field_h200_v3_f32l3.csv` (job 18192683) has identical accuracy columns but a timing hiccup at
N = 100k (19.1 ± 7.7 ms vs 12.0 ms in the same node's Fig 11 breakdown). The plotted error is `rel_total` (divided by the
sampled targets' self + far-field velocity, 2.25–4.66e-4 for N = 50k–4M). The grey line is read from
`data/paper_accuracy_v2.csv`: NeMO n-body's (`M_mom_v3_nb8lin_tr2_pc8c_diag`) translational PRMSE on the Fig 3 protocol at
φ = 0.1, N = 200, mean of 10 seeds = 4.65 %; it replaced a hand-typed "learned near-field PRMSE 7.5 %". Throughput
saturates at ~16.2 M updates/s from 1M to 4M.

## Figure 11 — runtime breakdown on the H200 (two panels)

Measurement needs an H200. From the root of the checkout to measure, on the cluster:

```sh
sbatch slurm/fig11_breakdown.sbatch
# interactive GPU-node equivalent:
python benchmarks/figure11_breakdown.py --backend widebvh --csv data/fig11_breakdown_h200_rerun.csv
```

Keep the `*_rerun.csv` path — the default `data/fig11_breakdown_h200.csv` holds the published rows
and is rewritten in place. Render on the laptop (CSV only, no GPU):

```sh
python figures/grand_M_perf.py                                          # canonical, from the published CSV
python figures/fig11_compare.py . data/fig11_breakdown_h200_rerun.csv   # rerun figure + old-vs-new table
```

Out: `figures/runtime_summary_two_panel*.{png,pdf}`.

## Figure 12 — end-to-end scaling on the H200

Same pattern:

```sh
sbatch slurm/fig12_scaling.sbatch
# interactive GPU-node equivalent:
python benchmarks/figure12_grand_M.py --backend widebvh --csv data/fig12_scaling_h200_rerun.csv
```

Render on the laptop:

```sh
python figures/grand_M_perf.py                                          # canonical
python figures/fig12_compare.py . data/fig12_scaling_h200_rerun.csv     # rerun figure + old-vs-new table
```

Out: `figures/grand_M_scaling_test_h200*.{png,pdf}`.

**Paper Fig 13 (H200 vs RTX 5090, v3):** `grand_M_perf.scaling_test_h200_vs_5090_v3()` →
`figures/gpu_scaling_h200_vs_5090_v3.pdf` (paper: `figs/gpu_scaling_h200_vs_5090.pdf`), from
`data/fig12_scaling_{h200,5090}_v3_f32l3.csv` (H200 `slurm/h200_v3/fig12.sbatch`: 50k–1.5M in one process, 1.75M and
2M each in their own; RTX 5090 `cloud/runpod_bench.py run fig12`, one process per size). Since 2026-10-17 it is two
panels at Fig 11's size — (a) runtime log-log with a linear-scaling guide through the H200 1M point, (b) throughput —
over all 10 sizes 50k–2M (it was bars + twin-axis lines over 5 sizes). The 5090/H200 runtime ratio goes 1.10 (50k) →
1.04 (200k) → 0.98 (500k) → 0.92 (1M) → 0.90 (2M).

Since 2026-10-18 it also draws the **RTX 4060 Laptop** (8 GB, 55 W) from `data/fig12_scaling_4060_v3_f32l3.csv`,
measured on the author's laptop with the 5090 job's protocol (one `docker/run_local.sh` process per size,
`--warmup 400` up to 200k, same clouds by md5; raw logs and manifest in `artifacts/logs/4060_v3_f32l3/`):

```bash
for n in 50000 100000 200000 500000 750000 1000000 1250000 1500000 1750000 2000000; do
  w=6; (( n <= 200000 )) && w=400
  bash docker/run_local.sh python benchmarks/figure12_grand_M.py --backend widebvh --near-op moments-v3 \
      --sizes $n --warmup $w --csv data/fig12_scaling_4060_v3_f32l3_$n.csv   # then merge, sorted by n
done
```

It holds 0.28–0.31 M updates/s at every size (160 ms at 50k, 3.34 s at 1M, 7.04 s at 2M; peak torch VRAM 2.8 GB at
2M), 4.8× the H200 runtime at 50k and 6.1–6.5× from 200k on.

## Figure 14 — 1M two-drop sedimentation (paper: `figs/img_drop_1m.pdf`)

Since 2026-10-18 the snapshots come from the **moments-v3** operator: pair model + pc8c diagonal, switch 8, widebvh far
field at fp32 level 3. They are rendered as lit spheres coloured by |V|/U_Stokes. The published version (2026-05-20)
predates the moments model and was drawn as a 35k-point scatter coloured by height.

Simulate on the laptop (RTX 4060: ~3.9 s/step, 100 steps, 445 s). The snapshots now carry velocities as well as
positions. Then render (warp-free, ~12 s on the GPU):

```bash
TORCH_COMPILE_DISABLE=1 bash docker/run_local.sh python benchmarks/two_suspensions_1M.py --near-op moments-v3 \
    --snapshots --t-final 1.0 --out-dir figures/drop_1M/moments_v3/     # log: artifacts/logs/two_drop_snapshots_v3_4060.log
python figures/drop_1m.py                                               # -> figures/img_drop_1m.pdf
```

How `figures/drop_1m.py` renders:
- It has its own z-buffer sphere splatter in torch. Each sphere is shaded at its true radius, with a key and fill light,
  two-scale screen-space AO and depth darkening, supersampled 3×.
- Diffuse light mixes each sphere's normal with the cloud surface's normal, taken from the smoothed depth buffer. The
  surface normal is kept at a low weight (`MACRO = 0.35`, `DEPTH_DARK = 0.20`). With 0.7 / 0.30 the clouds read as
  carved solids, and the film below looked like a groove.
- The front half (y < 0) of every cloud is cut away. This shows the trailing drop's column driving through the leading
  drop, which wraps around it.
- Camera: orthographic, azimuth −55°, elevation 22°. Near −45° the view runs along the lattice diagonal and the t = 0
  panel shows moiré.
- Colour map: viridis, as in Fig 9. Plasma was tried and rejected.
- Output: 6.5 × 4.34 in at 450 dpi, 3.0 MB. The panels share one scale and are aligned on the leading front; Δz under
  each panel is that front's displacement.

**The particle-free film between the drops is physical.** It is the clear fluid that separated the drops at t = 0,
squeezed into a draining film, as between two coalescing drops.
- It is in the positions, not in the rendering. The particles behave as tracers: their slip relative to the fluid is
  U_Stokes, against ~5,000 U_Stokes collectively, so over t = 1 they slip ~0.5a and cannot cross the film.
- `benchmarks/two_drop_film.py` measures it as the smallest leading-to-trailing particle distance. It is nearly uniform
  around the interface.

**Plain-RPY control.** `two_suspensions_1M.py --near-op rpy` runs RPY throughout (analytic self term, unchunked RPY
near pairs, widebvh RPY beyond 8). That needs ~30 GB, so it ran on the H200, from a scratch clone at 8d34d46 + this
script: `slurm/h200_v3/twodrop_rpy_snapshots.sbatch`, job 19412704, eager, 0.4 s/step. The raw log is in
`artifacts/logs/h200_v3_f32l3/h200v3_twodrop_rpy_19412704/`, and the snapshots were copied to `figures/drop_1M/rpy/`
(gitignored).

```bash
python benchmarks/two_drop_film.py --runs figures/drop_1M/moments_v3 figures/drop_1M/rpy
```

| t | film NeMO / RPY (a) | z range NeMO | median \|Δx\| RPY vs NeMO | RPY strays (>5a) | NN < 2a / < 1a (both) |
|---|---|---|---|---|---|
| 0.0 | 103.2 / 103.2 | −173 … 623 | 0 | 0 | 0 / 0 % |
| 0.2 | 88.5 / 88.5 | −685 … 136 | 0.05 | 0 | 26 / 0 % |
| 0.4 | 50.9 / 50.9 | −1203 … −282 | 0.13 | 0 | 61 / 6 % |
| 0.6 | 29.3 / 29.4 | −1723 … −569 | 0.26 | 226 | 49 / 10 % |
| 0.8 | 11.2 / 10.0 | −2243 … −760 | 0.39 | 828 | 43 / 6 % |
| 1.0 | 3.9 / 2.5 | −2765 … −899 | 0.54 | 1,655 | 36 / 4 % |

What the table shows:
- The film and the wrap-around are generic Stokes kinematics, not a NeMO artefact. Without the strays, RPY's z range
  matches NeMO's to within 2a. Its render (strays removed) is indistinguishable from Fig 14.
- **RPY strays:** from between t = 0.4 and 0.5 on, plain RPY flings a few particles up to ~1,900a sideways, 0.16 % of them by
  t = 1. Its far-field form is singular for nearly coincident spheres and has no overlap regularization on this path.
  NeMO's near field stays bounded there.
- **Overlaps:** in both operators most particles end up overlapping a neighbour. The flow compresses the initial
  lattice along one direction, and nothing in a mobility-only model keeps spheres apart. NeMO therefore evaluates its
  near field outside its training range (r ≥ 2.04) for most near pairs from t ≈ 0.2 on. The cloud shapes do not
  depend on this: they are set by the collective far field.

Against the 2026-08-17 snapshots in `figures/drop_1M/`, the physics is unchanged. That run's operator was not
recorded; the script's default was `baseline`.
- The cloud's z extent agrees to within 8a out of 2,600a of fall at t = 1, its maximum radius to within 1a, and the
  film to within 0.5a.
- The lattice jitter differs: seed 0 here, unrecorded there.

The run applies Fz = −9.81 per particle (U_Stokes = 0.52), while the paper text says F = [0, 0, −1]. |V|/U_Stokes and
the shapes do not depend on that choice, but the time labels do.
