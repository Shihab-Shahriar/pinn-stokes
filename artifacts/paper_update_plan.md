# Updating `nemo.pdf` for the v3 operator and the widebvh far field

Status as of 2026-10-11. This file is the companion of `~/nemo/update_plan.md`, which was rewritten the same day.

- **Roles.** That file is the edit list for the paper and cites this one as **R§n**. This file holds the provenance:
  - where each number comes from;
  - the decisions still open;
  - the measurements still needed;
  - the baseline-operator measurements behind the paper's current text (§4).
- **History.** This file started (2026-08) as the list of edits forced by the widebvh far field. Most of those edits are
  in the paper. They were measured on the **baseline** n-body operator (K = 10, switch 6, fp64 far field), and
  CLAUDE.md now puts every paper measurement on the v3 moments stack.

**Conventions.**
- **Line numbers** are `sections/` lines in `~/nemo` at `ca60211` (2026-10-02): `01`–`04` = `0N-*.tex`, `abs` =
  `nemo.tex:44`.
- **Figure numbers** are the paper's current ones. Fig 5, the baselines figure, was inserted on 2026-10-01, so the
  performance figures are **Figs 11 / 12 / 13**. Their scripts and CSVs keep the old names: `figure10_components.py` /
  `fig10_*`, `figure11_breakdown.py` / `fig11_*`, `figure12_grand_M.py` / `fig12_*`.

**Still true:** no treecode enters any accuracy number. `benchmarks/paper_accuracy_v2.py` sums the far field as direct
RPY:
- on the CPU operators via `far_field_2b='rpy'`;
- in `_GpuMomentsAdapter` in bounded chunks.
Far-field changes cannot move Figs 1–10.

## Status at a glance

| item | where | state |
|---|---|---|
| Fig 3 fresh MFS truths (12 legacy gap-0.05 cells) | Fig 3, 03:137 | **done 2026-10-11.** 12 truths regenerated (gap 0.1; legacy files in `tmp/nbody_moments_truth/legacy_gap005/`); 19 registered ops re-scored there, 162 ablation-variant rows dropped; Fig 3 re-rendered with ±1 std bands and copied. Prose still open (03:137–138) |
| Accuracy prose for Figs 2, 4, 5, 8; mean vs median; SD statements in 04 | 03:104, 114, 148–161, 256–258; 04:7, 11 | **open, new** (§2.1) |
| §2 methodology on v3 + learned diagonal | 02:55–110, 240, 316–323, 387, 403–525, 584–596; 01:57 | **open, new** (§2.2) |
| Figures on older models (6, 7, 9, 10, 14) | — | **open, decisions** (§2.3) |
| Performance section on v3 | 03:330–465, 471–475, 04, abs | **open.** Data complete at fp32 level 3; Fig 11(b) and Fig 12 renders missing (§1) |
| Fig 11: two subfigures, caption incl. (b), pair kernel 1214 / 497 M/s, ~2.4× | 03:338–361 | done (baseline numbers) |
| Fig 11(b) text: non-monotone throughput; MAC / asymmetry paragraph | 03:363–365 | done (baseline numbers) |
| Fig 12: caption, 1.1–6.0 %, 1.8 / 2.0 / 2.2×, far share 65.6 → 33.3 %, nsearch 4.9 → 1.0 % | 03:372–383 | done (baseline numbers); two nits open (§3.6, §3.7) |
| Fig 13: 2.3 → 4.0 M/s, 0.38 s at 1.5M, 5090 within 8 %, "despite FP64" argument dropped | 03:394–403 | done (baseline numbers); caption precision open (§3.4) |
| §2.4.3: barycentric–Lagrange p = 7, RPY in both terms, near-cutoff exclusion | 02:553–576 | done |
| **"MAC parameter of 0.3"** (falling-cloud paragraph) | **03:280** | **open.** The 09-30 status wrongly said "removed" (§3.9) |
| §3.4: 1,047,968 particles; 0.280 s, 107 / 172 ms, 42.1 s, +16 / −12 / 2 % | 03:442, 454 | done (baseline numbers) |
| H-HIGNN: 1.12 s, 56 s, < 5 GB, ~26×; 65.4M in 18.8 s | 03:456 | done (baseline numbers); precision clause open (§3.4) |
| Old Fig 12 TODO, stale "Left panel" comment | — | removed |
| Barycentric-FMM "order of magnitude slower"; low-order argument | 02:543 | **open** (§3.1, §3.2) |
| "LBVH" — production builds an SAH BVH | 02:76, 110, 331, 546, 550; abs | **open** (§3.3) |
| Precision: "accumulation in double precision", Fig 13 caption, A4500 sentence | 03:330, 397, 456 | **open** (§3.4) |
| "autotuning set to max" | 03:330 | **open** (§3.5) |
| Additions: modularity, translation-only far field (future work) | 03:475, 04 | **open** (§3.8) |

---

## 1. Performance section on v3

**What ran.** Everything below is the published v3 stack, launched as `--near-op moments-v3` (pc8):
- v3 moments pair model + `nbody_diag_v2_pc8c`;
- fp16 moments MLP, 2b NN through the distance LUT, switch 8;
- widebvh barycentric far field: p 7, `mac` 0.8, leaf 1024, **fp32 level 3**.

**Re-timings, by date:**
- **2026-09-23**, level 2: the first v3 re-timing, written up in `h200_v3_timing_report.md` with
  `data/*_h200_v3_f32l2.csv`.
- **2026-09-26**, level 3: everything on the H200 was re-run (sha `11288e6`).
- **2026-10-04**, level 3: the RTX 5090 and RTX A4500 runs.

So the paper can say "level 3 everywhere". Level 3 vs level 2: the far field is ~5 % faster, totals move < 1 %, and
accuracy is identical to 4–5 digits.

| item (paper line) | paper now (baseline) | v3, pc8, level 3 | source |
|---|---|---|---|
| Fig 11(b) (03:363) | 4.8 → ~11 → < 10 M/s at 4M; "not monotone", log factor erodes | 5.4 → 17.2 M/s at 1M, flat to 4M (16.5). rel_far 2.3–4.9e-4, rel_asym 3.6–4.5e-4 (4.54e-4 at 1M), both flat in N | `data/fig10_far_field_h200_v3_f32l3.csv` |
| near-field reference line (Fig 11 caption, 03:353) | 7.5 % | v3's PRMSE, e.g. 4.12 % (φ 0.1, N 200, Fig 4) | `data/paper_accuracy_v2.csv` |
| neighbours (03:379) | ~22 | ~50 (49,995,572 ordered pairs at 1M) | `data/fig11_breakdown_h200_v3_f32l3.csv` |
| NeMO-2b vs RPY (03:381) | 1.1–6.0 % slower | **faster at every size**: 9.06 vs 9.66 ms (10k), 71.5 vs 118.8 ms (1M). The 2b NN runs through the distance LUT; the analytic RPY near pass does not | same |
| n-body overhead (03:381) | 1.8 / 2.0 / 2.2× NeMO-2b (100k / 200k / 1M) | 3.9 / 5.1 / 7.8× NeMO-2b; 3.1 / 3.7 / 4.7× RPY | same |
| far share, nsearch (03:383) | 65.6 → 33.3 %; 4.9 → 1.0 % (10k → 1M) | 50.2 → 10.4 %; 5.3 → 0.8 % | same |
| Fig 13, H200 (03:401) | 2.3 → 4.0 M/s, then saturates; 0.38 s at 1.5M | 1.49 → 1.89 M/s (500k) → 1.78 (1.5M) → 1.75 (2M); 0.548 s at 1M, **0.843 s at 1.5M**, 1.145 s at 2M | `data/fig12_scaling_h200_v3_f32l3.csv` |
| Fig 13, RTX 5090 (03:403) | within 8 %; 5090 wins far field, H200 wins "TF32 near field" | within 10 %. 5090/H200 = 1.10 / 1.08 / 1.04 / 0.98 / 0.95 / 0.92 / 0.91 / 0.90 / 0.89 / 0.90 (50k → 2M). From 500k the 5090 wins far *and* near (L2 hypothesis, 96 vs 50 MB, not profiled). 0.763 s at 1.5M | `data/fig12_scaling_5090_v3_f32l3.csv`, `fig12_5090_v3_report.md` |
| two-drop, 50 steps (03:454) | 0.280 s/step; far 107 ms (38 %), near 172 ms (61 %) | **0.44 s/step** wall (435 ms GPU); far 66.7 ms (15 %), near 367.9 ms (85 %): n-body 356.1, self+2b 7.3, nsearch 4.2; torch peak 1.98 GB | `data/twodrop_1M_h200_v3_f32l3.csv` |
| two-drop, 150-step drift (03:454) | 150 steps 42.1 s; far +16 %, near −12 %, total within 2 % | **65.5 s**; far 64.6 → 74.5 ms (+15 %), near 379.4 → 361.1 ms (−5 %; pairs 50.3M → 45.8M), total 444.6 → 436.2 ms (−2 %). First vs last 10 steps | `data/far_field_drift_1M_h200_v3_f32l3.csv` |
| A4500 / H-HIGNN (03:456) | 1.12 s/step, 56 s per 50 steps, < 5 GB, ~26× | **3.18 s/step** (median 3.19, 3.08–3.50), 159.2 s per 50 steps, 3.58 GiB device (2.21 GiB torch), **~9.0×** | `data/twodrop_1M_a4500_v3_f32l3.csv`, `a4500_v3_twodrop_report.md` |
| capacity (03:456) | 65.4M in 18.8 s | **107,171,875 (475³) in 104.2 s per warm apply**, process 131,812 MiB. 476³ fails (memory). 65.45M (403³) takes 54.6 s | `data/max_particles_h200_v3_f32l3.csv` (int64 pair counts, ef61238) |
| RTX 4060, vs JFSD (03:465) | 4.4×10⁵ upd/s | **not measured.** A 3-step `--local --quick` rehearsal: 3.08 s/step ≈ 3.4×10⁵ | `a4500_v3_twodrop_report.md` |
| precision (03:330) | TF32 MLPs, fp64 accumulation, "same precisions as the accuracy results" | moments MLP **fp16** (tensor cores), 2b via fp32 LUT, far field fp32 level 3. Accuracy figures use the CPU operators: fp32 MLPs, exact RPY far field | `gpu_nbody_moments.py` (`moments_mlp_fp16=True`), `gpu_mob_2b.py` (`two_body_backend="lut"`) |
| framing (03:471, 475; 04:3, 5, 11; abs) | "cost comparable to the simplest pairwise operator", "modest premium", "tens of millions" | NeMO is 4.7× RPY at 1M; capacity ~10⁸; 1.5–1.9M upd/s on the H200 | above |

**Notes**
- **A noisy point.** The 100k row of the level-3 Fig 11(b) CSV reads 19.07 ± 7.67 ms; its neighbours are 9.2 and
  16.7 ms. The level-2 run reads 12.53 ms. Re-measure it, or the render shows a false dip (§5 #10).
- **Two drift runs disagree.** The level-2 drift run (`h200_v3_timing_report.md`) read far +32 % (67.5 → 89.3 ms); the
  level-3 run reads +15 %. This has not been investigated. Quote the level-3 run; it matches the baseline's +16 %.
- **The 2b term is a LUT.** The two-body heads collapse to a 1-D function of distance, tabulated at init and
  interpolated in the Warp kernel. This is the production default, not mentioned in the paper. It is why Fig 11(a)'s
  MLP-vs-RPY kernel comparison no longer describes what the operator does.
- **Fig 12's two-body comparators.** In `fig11_breakdown_h200_v3_f32l3.csv` they run at switch 8, so they are not
  comparable with the published switch-6 bars.
- **pc6** (`--near-op moments-v3-pc6`: the moments pair correction only at d ≤ 6; 2b NN, diagonal and far cutoff stay at
  8). This is a timing variant, not a trained operating point, and **no accuracy number exists** (§5 #9).

  | | pc6 | pc8 |
  |---|---|---|
  | H200, 1M | 319 ms, 3.13 M/s | 548 ms |
  | H200, 2M | 672 ms | 1145 ms |
  | H200 two-drop | 0.27 s/step | 0.44 s/step |
  | H200, 150 steps | 40.3 s | 65.5 s |
  | A4500 | 1.61 s/step, 80.5 s per 50 steps, 17.9× H-HIGNN | 3.18 s/step, 9.0× |

  Sources: `data/{fig12_scaling,twodrop_1M,far_field_drift_1M}_h200_v3_pc6_f32l3.csv` and
  `data/twodrop_1M_a4500_v3_pc6_f32l3.csv`.

**Renders.**
- **Fig 13 v3:** `figures/gpu_scaling_h200_vs_5090_v3.pdf`, from `figures/grand_M_perf.py:scaling_test_h200_vs_5090_v3`.
  It is not synced to `~/nemo/figs`.
- **Fig 11(b) and Fig 12:** no v3 render yet. Their renderers are `figures/component_performance.py` and
  `figures/grand_M_perf.py:runtime_breakdown()`. They will need the level-3 CSVs passed in, as was done for Fig 13.

**Decisions before rendering** (the author's; also listed in `~/nemo/update_plan.md`):
1. **Move §3.3–3.4 to v3?** This changes the "≈ RPY cost" headline.
2. **pc8 or pc6.** pc6 needs an accuracy run first.
3. **Fig 11(a):** keep it and explain the LUT, or drop it.
4. **Switch for Fig 12's two-body comparison operators.**

## 2. Accuracy section and methodology (added 2026-10-11)

### 2.1 Accuracy prose: numbers and sources

The figures are already in the paper; their paragraphs are stale.

- **Fig 2 (03:104–105).** `figures/fig2_nbody_acc.csv`, `pooled_prmse()` in `figures/fig2_nbody_acc.py`, as printed on
  the bars. Lin/ang:

  | stage | lin % | ang % |
  |---|---:|---:|
  | 2-body | 12.8 | 9.9 |
  | ℓ = 1 (b1) | 6.1 | 5.2 |
  | moments v3 | 3.5 | 3.2 |
  | + diagonal | 3.2 | 2.4 |

  - The TODO at 03:104 holds an older render's values.
  - Evaluation set: the `data/multibody_v2_cache_pc8c` validation split.
  - The K_max sentences go, because v3 runs with `max_neighbors=None`.
- **Fig 3 (03:137–138).** `data/paper_accuracy_v2.csv`, exp `fig3`, N 200.
  - Ops: `M_rpy`, `M_2b_sw8`, `M_mom_v3_nb8lin_tr2_pc8c_diag_pc6` (cutoff 6), `M_mom_v3_nb8lin_tr2_pc8c` (no diagonal),
    `M_mom_v3_nb8lin_tr2_pc8c_diag`. The 3-body curve was dropped 2026-10-11.
  - Final values (fresh truths, 2026-10-11), RPY / 2b / cutoff 6 / no diagonal / n-body:
    - φ = 10 %: 12.77 / 10.13 / 5.28 / 4.35 / 4.32 %;
    - φ = 20 %: 24.63 / 21.08 / 9.31 / 7.74 / 7.60 %.
  - Cutoff 6 costs 15–26 %.
  - The diagonal is ≤ 0.14 points in rel_rmse. It is rotational: prmse_ang 5.01 → 4.45 at φ = 20 %.
  - Fig 3 and Fig 4 now agree at N = 200 within 0.5 SE: 4.32 vs 4.12 at φ 10 %, 6.09 vs 5.79 at 15 %. The 03:134
    TODO is resolved.
- **Fig 4 (03:161).** Same CSV, op `M_mom_gpu_v3_diag`, N 20–1000; the Broms truths above N = 200
  (`fig4_large_n_report.md`). The error grows with N, e.g. φ 10 %: 1.95 / 4.12 / 7.30 % at N = 20 / 200 / 1000.
  - Cause: the pairwise RPY far field beyond 8 misses screening (`fig3_n300_investigation.md`).
  - RPY/NeMO is 4–7× at N = 20 and ~2× at N = 1000.
- **Fig 5 (no paragraph yet).** `reproduction.md` §Baselines figure, `sd_comparison_report.md`,
  `hignn_comparison_report.md`. Translational PRMSE under gravity, φ 2.5 → 20 %:

  | op | PRMSE % | × NeMO |
  |---|---|---|
  | NeMO | 0.66 → 2.82 | — |
  | HIGNN | 1.01 → 6.90 | 1.5–2.5× |
  | RPY | 1.13 → 7.74 | 1.7–2.8× |
  | SD as shipped | 2.16 → 25.2 | 3.3–8.9× |
  | SD far field alone | 0.08 → 0.77 | dense O(N³) |

- **Fig 8 (03:256–258).** `reproduction.md` §Figure 7, `figures/fig7_helen_3body.csv`. Results for v3, against
  Wilson:
  - mean |deviation| 0.0040 overall, 0.0012 for S ≥ 2.1. SD: 0.0037 / 0.0035;
  - Ω error vs MFS at S = 2.01 / 2.1 / 2.5 / 3 / 4 / 6: +22 / −2 / −1 / +1 / −2 / −2 %;
  - U3 at S = 2.1: +3.6 %;
  - closer than SD in 10 of 24 cells.
  - S = 2.01 is below the training minimum gap of 0.05.
- **03:114.** "median over ten runs": the harness and the Figs 3–5 captions use the seed mean.
- **04:7, 04:11.** The SD benchmark that 04 calls a "useful next step" is Fig 5. SD as shipped is less accurate than
  NeMO there.

### 2.2 Methodology: what §2 says vs the published stack

| paper | published stack | source |
|---|---|---|
| Alg. 1 and 02:448–525: up to K_max = 10 neighbours by smallest q_k; 10-dim descriptor + mask; 114 inputs | every neighbour within 8 of the pair midpoint (`max_neighbors=None`); band moments (s_a, v_a, Q_a) in 8 overlapping unit tents → 72 rotation-invariant, swap-even invariants + 4 pair features = 76 inputs | CLAUDE.md 4b/4e, `nbody_features.moment_features`, `moments_for_nbody.md` |
| 02:387: 5-scalar axisymmetric basis for m_t^(n), "cannot represent all azimuthal couplings" | 93 coefficients on analytic TT / RR / TR bases, split corners TR = T₁ + T₂, RT = T₁ − T₂; reciprocity and O(3)-equivariance by construction. Validation lin/ang 3.87 / 15.5 (v2) → 3.15 / 8.3 % (v3) | `nbody_v3_report.md`, `src/nbody_moments.py` (`bases_v3`, `assemble_block_v3`) |
| 02:403: 6-layer MLP, widths alternating 64 and 128; ≈ 4×10⁴ MACs | `MultiBodyMoments` 76 → 128 → 64 → 128 → 64 → 93 (≈ 4.0×10⁴ MACs, so the number survives) | `src/model_archs.py` |
| 02:240: "We omit the many-body self term m_s^(n)" | learned per-particle diagonal `SelfBlockMoments` (`nbody_diag_v2_pc8c.pt`): particle-centred band moments over all k within 8 → symmetric 6×6 correction to M_ii | `nbody_diag_report.md` |
| 02:321–323: 2b NN no better than RPY beyond 6a; single r_c | all learned terms (2b NN, pair correction, diagonal) run to 8. NN vs RPY differs by ~2e-4 in 6–8; the gain is the many-body correction out to 8 (Fig 3 φ 0.2: 9.1 → 7.4 % on v2) | `pair_cutoff_ablation.md` |
| 02:584–596: shell sampling, 2K candidates, top K by q_k, unit force on the source only | dataset v2: full grand M from `BatchedMFS` for 62,448 configurations (uniform, grown, lattice, chain); labels R = ½(M_ts + M_stᵀ) − M2b_ts; L1 over the 36 block entries; 10 % hold-out split by configuration | `mfs_batched_report.md`, `nbody_v2_retrain_report.md`, CLAUDE.md 4c / 7a |
| 03:22: 20 % test split | 10 % (configuration seed % 10 == 0) | `experiments/train_nbody_v2.py` |
| 01:57: three neural-network blocks | four (+ the many-body diagonal) | — |

### 2.3 Figures and the model each shows (by `cmp` of `~/nemo/figs` against `figures/`, 2026-10-11)

| paper fig | model | script | note |
|---|---|---|---|
| 2, 4, 5, 8 | v3 + diag | `fig2_nbody_acc.py`, `fig4_n_acc.py`, `fig_baselines_gravity.py`, `fig7_helen_3body.py` | in sync |
| 3 | v3 + diag | `fig3_phi_acc.py` | in sync (fresh truths, ±1 std bands, 2026-10-11) |
| 6 | v2 pc8 + diag | `fig5_deep_dive.py` (hard-codes the pc8 models) | re-render on v3? |
| 7 | v2 pc8c, the short-lived `_w025` weights (CLAUDE.md 4c) | `fig6_chain_drag.py` (defaults to pc8; the paper run passed pc8c) | re-render on v3? |
| 9 | v2 pc8 + diag; widebvh `mac` 0.8 | `fig8_single_drop.py` (hard-codes the pc8 `.wt`) | re-render on v3? 03:280 still says MAC 0.3 |
| 10 | b1 (published panels) | `fig9_rk4_3sphere.py` | the repo's pc8c run (`figures/rk4-*.pdf`, 09-07) was worse: 3.27 vs 1.44 radii mean deviation vs MFS; v3 never run |
| 11–13 | baseline | see §1 | v3 data in; Fig 13 rendered |
| 14 | b1 + Warp far field (Aug) | — | the v3 two-drop runs produced timings only |

## 3. Text edits still open

These are needed whichever operator the performance section ends up on.

**3.1 `02:543` — the barycentric-FMM citation.** *"a GPU-accelerated barycentric FMM implementation
\cite{wilson2021gpu} was about an order of magnitude slower"* now reads as an argument against the method we
adopted. Reword it in the fewest words: that implementation is older, and we reuse only its barycentric–Lagrange
moments, nothing else of the FMM pipeline.

**3.2 `02:543` — the low-order argument.** *"This pushes the fast-summation method toward low-order approximations
…"* is reversed by the measurements. Remove it.
- At matched error (~7e-4), p = 7 costs 95 ms against p = 3's 310 ms at 1M. The tighter `mac` that low order needs
  takes the near pairs from 10.5M to 62.4M.
- The Cartesian Taylor policy at order 4 confirms it: it needs a 2.4× tighter `mac` and is 1.24× slower end to end
  (`cartesian_far_field_report.md` §7).
- Optional clause for the far-field equation: the old Stokeslet M2P had a 6.8e-3 RPY-mismatch floor that no MAC could
  lower.

**3.3 `02:76, 110, 331, 546, 550`, abstract — "LBVH".** Algorithm 1, §2.4 and the abstract say Linear BVH, and §2.4.3
cites Karras' LBVH construction.
- The production tree is a binary **SAH-built** cuBQL BVH (`WidebvhFMM(bvh_builder="sah")`, `TC_BVH_BUILDER=sah`;
  CLAUDE.md).
- `widebvh_far_field_report.md` still says LBVH.
- Decide the wording; the BVH-vs-octree argument itself is unaffected.

**3.4 Precision disclosures.** The paper never says the far field runs in fp32, or that the moments MLP runs in fp16.
- **`03:330`:** *"Velocity accumulation is performed in double precision"* and *"These are the same numerical precisions
  used … for the accuracy results"* are both false under v3:
  - far field fp32 level 3;
  - moments MLP fp16; in the v2 port the fp16 MLP moved the pair correction by 1.36e-3 from the CPU reference
    (`gpu_moments_port_report.md`);
  - the accuracy runs use the CPU operators.
- **Fig 13 caption (`03:397`):** under v3 both cards run level 3. If the baseline numbers stay instead: H200 level 2
  (fp32 M2P/P2P, fp64 upward pass), RTX 5090 level 3.
- **A4500 sentence (`03:456`):** level 3. Check which precision H-HIGNN \cite{hignn25} runs at before calling the
  comparison like-for-like.
- **Add the accuracy cost once.** Level 3 vs fp64 (two-drop, N = 1.05M, against an exact fp64 sum):
  - rel. L2 1.13e-6 → 1.14e-6 under gravity;
  - 3.09e-4 unchanged under random loading;
  - over 100 sedimentation steps the trajectories differ by at most 0.035 radii (`consumer_gpu_far_field_report.md`).
  - Truncation dominates at `mac` 0.8.

**3.5 `03:330` — "autotuning set to max".** True for the operators: `gpu_mob_2b.py` and `gpu_nbody_moments.py`
compile with `mode="max-autotune"`. Not true for Fig 11(a)'s pair-kernel benchmarks: `benchmarks/figure10_components.py`,
`bench_rpy.py` and `benchmark.py` use the default mode. Either scope the sentence or change the scripts (which moves
Fig 11(a)).

**3.6 `03:379` — "median of five timed runs".** The caption and the protocol say six. Fix it to six.

**3.7 `03:383` — why the far-field share falls.** The paper attributes it to the O(NK²) many-body term growing faster
than the O(N log N) treecode. At fixed φ, K is constant, so the near field is O(N) and that cannot be the cause.
- The measured cause is the far field's near-constant build cost: 4.6 ms at 10k and 7.0 ms at 1M (v3, level 3,
  `build_ms` in `data/fig10_far_field_h200_v3_f32l3.csv`; 4.7 / 7.0 ms in the baseline fp64 run). It is almost the
  whole far field at small N, and it amortises.
- The same `03:383` line carries a TODO to derive O(NK²) in §2.

**3.8 Additions.**
- **Modularity (`03:475`; extend the sentence, two clauses).** The far field was replaced a second time with no
  retraining: 37× more accurate and up to 4.6× faster (`widebvh_far_field_report.md`). The Fig 12 control shows only that
  segment moving (§4). Over 150 drift steps the near field's mean is the same under both far fields to 0.08 %
  (172.43 vs 172.57 ms). These are baseline-operator measurements.
- **Future work (`04`).**
  - The far field is translation-only: torques get no far-field contribution, and the RT/TR/RR blocks are zero beyond
    the switch distance. At switch 6 this was a 5.8 % gap to the dense-RPY grand matrix, against 4e-4 truncation
    (`treecode_symmetry_report.md` §6). Not re-measured at switch 8.
  - Optional: the pairwise far field misses the suspension's screening, which is Fig 4's growth with N. One analytic
    stresslet reflection plus a retrain takes gravity N = 200 from 0.66–3.19 % to 0.10–0.57 % (v2 models; no treecode
    port; `fts_reflection_report.md`).
- **Optional, partly in already.**
  - Symmetry. The paper has 4.6e-4 and "two orders below". Not yet in:
    - the treecode is the sole source of asymmetry;
    - asymmetry = √2 × truncation error (measured 1.408–1.414);
    - the negative eigenvalues come from the near field (33, with and without the tree; baseline operator).
  - A footnote that "sum everything, then subtract the near pairs" fails at any useful `mac`.
  - The drift contrast with the old Warp far field: +278 % vs +16 % (baseline) / +15 % (v3, level 3) over 150 steps.

**3.9 `03:280` — "With a MAC parameter of $0.3$".** This sits in the falling-cloud paragraph and is still in the text.
Fig 9 ran on widebvh with `mac` 0.8 (`fig8_single_drop.py`), a different criterion from Warp's `theta`. Cite the §2.4.3
definition rather than swapping the number.

---

## 4. Reference: the baseline-operator measurements behind the current text

Keep this section until §1 replaces these numbers.
- All runs: H200, φ = 0.1, `mac` 0.8 / p 7 / leaf 1024.
- One process per (N, operator); traps in CLAUDE.md, "Pitfalls".
- Paper numbers: Fig 11 = `figure10_components.py`, Fig 12 = `figure11_breakdown.py`, Fig 13 = `figure12_grand_M.py`.

**Fig 11** (`benchmarks/figure10_components.py --panel both` → `data/fig10_{pair_kernels,far_field}.csv`, rendered by
`figures/component_performance.py`)
- **Pair kernel** at 2^22: RPY 1214 M/s (published 1023), m_t^(2) 496.5 (published 495). The CSV keeps both
  protocols: `published` (1 warm / 3 timed, compile inside the window) and `matched` (10 / 50, plotted). They agree to
  1 % at 2^22.
- **Far field** 50k…4M, fp64, cutoff 6: rel_far 2.27e-4…5.05e-4; rel_asym 3.80e-4…4.61e-4, flat across the n-body
  chunking boundary; 191 ms at 2M, 403 ms at 4M.
- **Excluded sizes:** 5k and 10k (~7 ms build cost) are left out via `min_n` in `_load_far_field`.
- **Clouds:** 2M and 4M from `cluster.uniform_cluster_generation_large(0.1, N, seed=0)`.
- **rel_asym** = ‖M − Mᵀ‖_F / ‖M‖_F, from `benchmarks/symmetry_treecode.py:hutchinson`.
  - Method: 24 Rademacher probes (seed 2) over all probe pairs, using E[(uᵀMv)²] = ‖M‖_F² and
    E[(uᵀMv − vᵀMu)²] = ‖M − Mᵀ‖_F². Costs 24 applies instead of 6N.
  - Checks: against a dense assembly at N = 150 the ratio is 0.933; standard error ~13 %.

**Fig 12** (`benchmarks/figure11_breakdown.py` → `data/fig11_breakdown_h200.csv`, rendered by
`figures/grand_M_perf.py:runtime_breakdown()`)
- **Rebuilding the published figure:** `--from-logs` re-parses its captures (`figures/runtime_breakdown/*_h200.txt`)
  and reproduces them within 1.9 %. The published figure came from a hand-transcribed dict, kept as
  `figures/plot_runtime_breakdown.py`.
- **Conventions:**
  - Panel (a) is the operator's end-to-end timer. ~0.6 ms of staging is outside the segments (`unaccounted_ms`).
  - Neighbour search is counted once; the old figure summed two timers of one interval.
  - Medians over six timed applies.
- **Backend keys:** `warp-published` (what the paper said), `warp` (A/B control at HEAD), `widebvh`. Use `warp` for
  "what the swap bought".
- **Control at 1M:**
  - far field 226.48 → 91.70 ms (2.47×); by size 1.00 / 0.98 / 1.27 / 2.09 / 2.47× over 10k…1M.
  - self+2b 28.07 / 28.08, n-body 151.65 / 151.64, nsearch 2.61 / 2.65 ms.
  - total 410.09 → 275.10 ms.
  - Under `warp` the n-body overhead stays 1.5–1.7×. Its rise to 2.24× under widebvh is the 2b operator getting
    cheaper, not the n-body term.
- **Cross-checks:** Fig 13 at 200k agrees to 0.5 % (total) and 0.7 % (far). The far-field sweep reads 0.9–6.2 % below
  Fig 12's far segment, since its tighter loop leaves out a per-call overhead.
- These runs predate the 2b distance LUT. The rerun at `2dbd6a7` (`data/fig11_breakdown_h200_rerun.csv`, commit
  34f71eb) shows the LUT cutting self+2b by ~90 %.

**Fig 13** (`figures/grand_M_perf.py:scaling_test_h200_vs_5090`; the paper's `figs/gpu_scaling_h200_vs_5090.pdf`,
2026-08-23, stops at 1.5M)
- **H200 column:** `data/fig12_scaling_h200_f32l2.csv`, level 2 (`fig12_h200_f32l2_report.md`). 3.97M upd/s from
  750k, 252 ms at 1M, 504 at 2M; fp64 280 / 570 ms; process VRAM 6.2 / 9.0 GB at 1M / 2M.
- **RTX 5090 column:** `data/fig12_scaling_5090.csv`, RunPod, level 3 (`fig12_5090_runpod_report.md`). A flat
  1.07–1.08× off the H200 from 50k to 2M. Its far field is faster from 100k up (101 vs 124 ms at 2M); the remaining
  gap is the TF32 near field (441 vs 380 ms). 2M in 0.54 s. 50k needs `--warmup 400` (GeForce idle clocks).
- **Precision:** fp64 vs level-3 far field on the two-drop:

  | card | far, fp64 | far, level 3 | step |
  |---|---|---|---|
  | RTX 4060 laptop | 8.05 s | 0.35 s | 10.75 → 2.52 s |
  | RTX A4500 | 6.14 s | 0.215 s | 7.13 → 1.12 s |

**§3.4 two-drop, N = 1,047,968** (`benchmarks/far_field_drift.py` → `data/far_field_drift_1M.csv`, 150 steps, same
seeded cloud for both backends, fp64)

| | published | warp, re-measured | widebvh |
|---|---|---|---|
| per step | 0.48 s | 0.626 s | 0.280 s |
| far / near | 283 / 182 ms | 452 / 173 ms | 107 / 172 ms |
| first 150 steps | 74 s | 93.9 s | 42.1 s |
| far field, steps 0–9 → 140–149 | — | 256 → 969 ms (+278 %) | 98.9 → 115.2 ms (+16 %) |

- **The published 74 s does not reproduce.** It matches 150 × the early-step rate.
- **The old 50-step aggregate hid the divergence.** `data/widebvh_perf_nemo_distros.csv` covers steps 0–49, and
  the backends only diverge after step 50.
- **A4500** (`A4500_docker.md`, `nemo:2.0`, level 3, 50 timed steps after 5 warm-up):
  - 1.12 s/step (1.07–1.17): far field 215 ms (19 %), near field 901 ms (self+2b 263, n-body 628).
  - 55.9 s per 50 steps.
  - Memory: 2.58 GB torch peak, plus the treecode's ~0.7–1.8 GiB of raw `cudaMalloc`, hence "under 5 GB".
  - Speedup: 28.8 / 1.118 = 25.8×.
  - The published 2.6 s was a Warp run with no surviving log.
- **Capacity** (`max_particles_h200_f32l2_report.md`, level 2): 65,450,827 (403³) runs sustainably at 18.75 s per
  apply, with `empty_cache()` per step and `TC_PAIR_BUDGET_GB=11`. 404³ runs out of memory in
  `_per_particle_topk`.

---

## 5. Measurements still needed

| # | measurement | for | state |
|---|---|---|---|
| 1 | v3 renders of Fig 11(b) and Fig 12 from the level-3 CSVs | §1 | open, after the §1 decisions |
| 2 | v3 RTX 5090 Fig 13 column (RunPod, level 3) | 03:403 | **done 2026-10-04**: `data/fig12_scaling_5090_v3_f32l3.csv`, `figures/gpu_scaling_h200_vs_5090_v3.pdf`, `fig12_5090_v3_report.md` |
| 3 | v3 A4500 two-drop, 50 steps, level 3 | 03:456 | **done 2026-10-04**: 3.18 s/step, `a4500_v3_twodrop_report.md` |
| 4 | v3 RTX 4060 two-drop throughput | 03:465 (JFSD) | open; only a 3-step rehearsal (~3.4×10⁵ upd/s) |
| 5 | v3 H200 items at level 3 | §1 | **done 2026-09-26** (`11288e6`): `data/{fig10_far_field,fig11_breakdown,fig12_scaling,twodrop_1M,far_field_drift_1M}_h200_v3[_pc6]_f32l3.csv` |
| 6 | capacity after int64 pair counts | 03:456 | **done** (ef61238): 475³ = 107.2M, 104.2 s per apply, `data/max_particles_h200_v3_f32l3.csv` |
| 7 | the baseline A4500 per-step CSV (`/persistent/results/a4500_two_drop_fp32.csv`) | provenance of 1.12 s | moot (#3 done) |
| 8 | Fig 3: regenerate the 12 legacy N = 200 truths and re-score | Fig 3, 03:137 | **done 2026-10-11** |
| 9 | pc6 accuracy: harness op = the v3 stack with `pair_cutoff=6`, on the Fig 3/4 protocols | §1 decision 2 | **Fig 3 done 2026-10-11** (`M_mom_v3_nb8lin_tr2_pc8c_diag_pc6`, +15–26 % vs pc8); Fig 4 / gravity open |
| 10 | re-measure the level-3 far-field 100k point (19.07 ± 7.67 ms) | Fig 11(b) | open |
| 11 | v3 run of the three-falling-spheres test (`fig9_rk4_3sphere.py`) | Fig 10 | open, if chosen |
| 12 | v3 re-renders of Figs 6, 7, 9 (and new two-drop snapshots for Fig 14) | §2.3 | open, if chosen |
| 13 | translation-only far-field gap at switch 8 (`treecode_symmetry_report.md` §6 protocol) | 04 future work | optional |
