# The n-body correction: summary of the work

**Role.** NeMO's mobility is self + two-body NN, plus RPY beyond the switch distance. The n-body term is a learned
per-pair 6×6 correction `R_ts`, added on top of the two-body block. It models the screening by the neighbours of the
pair. A learned per-particle diagonal correction to `M_tt` sits beside it.

## Notation
All lengths are in sphere radii (a = 1), so two touching spheres are at distance 2.

**Particles and geometry**

| symbol | meaning |
|---|---|
| t, s | the **target** and **source** particle of a pair. The block `M_ts` gives t's motion caused by the force and torque on s. |
| k | a **neighbour** of the pair: any other particle, k ≠ t, s |
| `x_t`, `x_s`, `x_k` | particle centres |
| d | pair distance `‖x_t − x_s‖` (≥ 2) |
| `s_vec` | `x_s − x_t`, the pair vector as the code stores it (target to source) |
| `ẑ` ("z-hat") | the **pair axis**: the unit vector from source to target, `ẑ = (x_t − x_s)/d = −s_vec/d`. Swapping t and s flips its sign. |
| m | pair midpoint `(x_t + x_s)/2`, the same for (t, s) and (s, t) |
| `r_k`, `r̂_k` | neighbour k's position relative to the midpoint, `x_k − m`, and its unit vector `r_k/‖r_k‖`. The diagonal model measures from the particle instead, `x_k − x_t`. |
| `d_kt`, `d_ks` | neighbour k's distances to the target and to the source |
| r_c | neighbourhood radius about the midpoint: 8 for the moments model, 6 for b1 |
| K | number of neighbours of a pair (capped at 10 in b1, unbounded in the moments model) |
| `d̄` | 4.69, the mean pair distance of the training rows; centres the pair scalars |
| φ | volume fraction of the suspension |

**Mobility blocks**

| symbol | meaning |
|---|---|
| M | grand mobility matrix (6N × 6N): maps every particle's force and torque `[F; T]` to every particle's velocity and angular velocity `[U; Ω]` |
| `M_ts` | its 6×6 block for target t and source s. `M_tt` is a particle's own (diagonal) block. |
| TT, TR, RT, RR | the four 3×3 sub-blocks of a 6×6 block, laid out as `[TT TR; RT RR]`. TT: U from F. TR: U from T. RT: Ω from F. RR: Ω from T. |
| `M2b_ts` | the two-body NN's prediction of `M_ts`, which ignores all neighbours |
| `R_ts` | the residual the n-body model learns: `½(M_ts + M_stᵀ) − M2b_ts` |
| ΔTT, ΔTR, ΔRT, ΔRR | the model's predicted correction for each sub-block |
| `c_β`, `T_β` | one predicted scalar coefficient and the fixed 3×3 basis tensor it multiplies |

**Bands and moments** (moments model and diagonal)

| symbol | meaning |
|---|---|
| a | band index, 1 … 8. Dropped when only one band is discussed. |
| `c_a` | centre radius of band a: 0.5, 1.5, …, 7.5 |
| `w_a(r)` | tent weight of band a for a neighbour at distance r |
| `s_a`, `v_a`, `Q_a` | band a's count (a scalar), dipole (a 3-vector) and quadrupole (a symmetric, traceless 3×3 matrix) |

**Vector and matrix operations**

| symbol | meaning |
|---|---|
| I | 3×3 identity |
| `Xᵀ` | transpose |
| `u·v`, `u × v` | dot and cross product |
| `u vᵀ` | outer product, the 3×3 matrix with entries `u_i v_j`. `ẑẑᵀ` projects onto the pair axis, and `I − ẑẑᵀ` onto the plane perpendicular to it. |
| `‖u‖`, `‖X‖` | Euclidean length of a vector; Frobenius norm of a matrix |
| `tr X` | trace |
| `ε_abc` | Levi-Civita symbol: +1 for an even permutation of (1, 2, 3), −1 for an odd one, 0 otherwise |
| `E(u)` | cross-product matrix of u, `E(u)_ab = ε_abc u_c`, so `E(u) w = w × u`. It is antisymmetric. |
| `S(X)`, `Alt(X)` | `X + Xᵀ` (symmetric) and `X − Xᵀ` (antisymmetric) |
| `[A, B]` | commutator `AB − BA` |

**Symmetry terms**

| term | meaning |
|---|---|
| swap | exchanging the roles of t and s, i.e. going from `M_ts` to `M_st` |
| swap-even, swap-odd | unchanged, or sign-flipped, by the swap. `ẑ` is swap-odd; d, m and the band moments are swap-even. |
| ẑ-even, ẑ-odd | a tensor unchanged, or sign-flipped, when `ẑ` is replaced by `−ẑ`. In practice, count its explicit factors of `ẑ`. |
| reciprocity | `M_st = M_tsᵀ`, which makes the grand mobility symmetric |
| O(3) | all rotations and reflections |
| true tensor, pseudotensor | a pseudotensor picks up an extra sign under a reflection. A basis with one ε (one `E(·)` or one cross product) is a pseudotensor. Force and velocity are true vectors; torque and angular velocity are pseudovectors. |
| class 1, class 2 | the two kinds of TR/RT bases, defined under "Moments model" |

**Abbreviations and metrics**

| term | meaning |
|---|---|
| MFS | method of fundamental solutions, the reference Stokes solver that gives the training labels and the truths |
| RPY | Rotne–Prager–Yamakawa, the analytic far-field mobility used beyond the switch distance |
| MLP | the fully connected network that outputs the coefficients |
| PRMSE | relative error `‖pred − truth‖ / ‖truth‖` over all particles, in %. "lin" uses the velocities, "ang" the angular velocities, "total" all six components. |
| pc8c | the published training cache: pairs corrected to d ≤ 8, with the chain family |

## Data
- **Original dataset:** 49,400 rows of ≤ 10 neighbours, sampled about the *target*. Each row is one random
  force/torque on the source, labelled with the target velocity from fine MFS.
  - The saved notebook built its residual labels with `−s_vec`, which flips the RT blocks.
  - That artefact produced the "2-body only 38 % / 199 %" numbers; the true values are 6.8 % / 16.4 %.
  - The operator convention (`+s_vec`) is now pinned by a test.
- **New dataset (`BatchedMFS`):** batched multi-RHS GMRES MFS (Triton/torch), which returns the *full* grand
  mobility M per configuration.
  - Four families: `uniform` (RSA box), `grown` (cluster growth at gap δ), `lattice` (jittered cubic patch) and
    `chain` (quasi-1D line, so that collinear arrangements such as Fig 6's chain are covered).
  - Size: 62,448 configurations, 12.8 M ordered pairs within 6 radii, about 4.5 GPU-h on H200s.
- **Labels:** full residual blocks `R = ½(M_ts + M_stᵀ) − M2b_ts`, with the two-body block evaluated exactly as the
  operator does it. One unordered row per pair is enough because the models are reciprocal by construction.
  - The cache `multibody_v2_cache_pc8c` holds 9.98 M pairs with d ≤ 8.
  - The train/validation split is at configuration level (`seed % 10 == 0`).

## Architectures

Every model writes its correction to one 6×6 block (a pair block, or a particle's own block for the diagonal) as

```
[ ΔTT  ΔTR ]      each 3×3 sub-block = Σ_β c_β T_β
[ ΔRT  ΔRR ]      c_β = MLP(scalar inputs),  T_β = analytic 3×3 basis tensor
```

The MLP sees only rotation-invariant scalars. All direction information enters through the basis tensors, which is
what makes the output rotate correctly with the configuration.

Symbols are defined in the Notation section above.

**Rules every basis obeys.**
- **O(3):** TT and RR bases are true tensors (no ε, or an even number of them). TR and RT bases are pseudotensors
  (exactly one ε), because torque and angular velocity are axial vectors.
- **Reciprocity `M_st = M_tsᵀ`:** swapping t and s flips ẑ and leaves the coefficients unchanged, since every scalar
  input is swap-even. A basis added identically wherever it is used must then satisfy `T(−ẑ) = T(ẑ)ᵀ`: it is either
  ẑ-even and symmetric, or ẑ-odd and antisymmetric. We call these *class 1*.

### b1 baseline (the paper's n-body model)
- **Neighbourhood:** the 10 particles within 6 of the pair midpoint with the smallest `d_kt·d_ks`, zero-padded.
- **Scalar inputs (114):**
  - 4 pair scalars: `d − d̄`, `d − 2`, `(d − d̄)²` and `(d − d̄)⁴`, where `d̄ = 4.69` is the training mean.
  - 10 swap-symmetric scalars per neighbour slot (100): `d_ks + d_kt`, `|d_ks − d_kt|`, `d_ks·d_kt`, `|u|/d`,
    `(u/d)²`, `ρ/d`, `1/d_ks + 1/d_kt`, `1/(d_ks·d_kt)`, `|1/d_ks − 1/d_kt|`, and the cosine of the angle t–k–s.
    Here `u = ẑ·r_k` and `ρ = ‖r_k − u ẑ‖` are the neighbour's axial and radial coordinates about the pair midpoint.
  - 10 padding-mask flags.
- **Network:** MLP 114 → 128 → 64 → 128 → 64 → 5 (Tanh).
- **Bases:** the two-body ones (the paper's Eq. 17), 5 coefficients in all:

  | sub-block | bases |
  |---|---|
  | TT | `ẑẑᵀ`, `I − ẑẑᵀ` |
  | RR | `ẑẑᵀ`, `I − ẑẑᵀ` |
  | TR = RT | `E(ẑ)` |

  The neighbours change only these five scalars. Every correction is therefore axisymmetric about ẑ, and the direction
  of an off-axis neighbour cannot show up in the tensor structure.

### Moments model
**Neighbourhood:** every particle k ≠ t, s within r_c = 8 of the pair midpoint m, with no cap on K. Pairs are
corrected up to d ≤ 8. Each neighbour is described by `r_k = x_k − m` and its unit vector `r̂_k`.

The construction is easiest to follow for a single radial band. The full model uses eight copies of it.

#### One band
Think of a band as a hard spherical shell of unit width around the midpoint: the neighbours k whose distance
`‖r_k‖` from the midpoint lies in [c − ½, c + ½). Summing over just those neighbours gives the band's three moments:
- **count** `s = Σ_k 1`: how many neighbours are in the shell;
- **dipole** `v = Σ_k r̂_k`, a 3-vector: which side of the pair the shell's neighbours sit on;
- **quadrupole** `Q = Σ_k (r̂_k r̂_kᵀ − I/3)`, symmetric and traceless: whether those neighbours line up along an axis
  or spread over a plane, and which axis or plane.

The midpoint is the same for (t, s) and (s, t), so the moments are swap-even; only ẑ flips.

**Scalar inputs from one band (9).** The MLP cannot take the components of v or Q directly, because they depend on
the coordinate frame. The band is reduced to 9 rotation-invariant, swap-even scalars:

| invariant | what it measures |
|---|---|
| `s` | how many neighbours are in the band |
| `‖v‖²` | how one-sided the band is |
| `(ẑ·v)²` | the dipole's component along the pair axis |
| `ẑᵀQẑ` | neighbours concentrated along the axis versus across it |
| `‖Qẑ‖²` | the above, plus how far the quadrupole's principal axes are tilted from ẑ |
| `tr Q²`, `tr Q³` | strength of the quadrupole and its shape (prolate or oblate) |
| `vᵀQv` | whether the dipole points along the quadrupole's long axis |
| `(ẑ·v)(ẑᵀQv)` | dipole–quadrupole coupling seen through the axis; each factor flips sign under the swap, the product does not |

**Basis tensors from one band.** The same moments, combined with ẑ, give 3×3 tensors that rotate with the
configuration. TT and RR share one set of bases, each block with its own coefficients. The TR and RT corners take two
classes:
- **Class 1:** `T(−ẑ) = T(ẑ)ᵀ`, added to both corners alike (TR += cT, RT += cT).
- **Class 2:** `T(−ẑ) = −T(ẑ)ᵀ`, added with opposite signs (TR += cT, RT −= cT). Reciprocity needs only
  `TR_st = RT_tsᵀ`, and class 2 satisfies it.

So `TR = T1 + T2` and `RT = T1 − T2`, where T1 and T2 are the class-1 and class-2 sums.

| sub-block | basis tensors |
|---|---|
| TT, RR | `Q`, `S(ẑẑᵀQ)`, `Alt(ẑ vᵀ)` |
| TR, RT class 1 | `E(Qẑ)`, `S(ẑ (ẑ × v)ᵀ)` |
| TR, RT class 2 | `E(v)`, `(ẑ·v) E(ẑ)`, `[E(ẑ), Q]` |

One band therefore carries 11 coefficients: 3 TT + 3 RR + 2 TR class 1 + 3 TR class 2.

**Constant bases.** Three bases depend on no band: `I` and `ẑẑᵀ` (each used in TT and in RR) and `E(ẑ)` (TR, class
1). They span the same space as the b1 / two-body bases, so they carry 5 coefficients.

With a single band the model would read 4 pair scalars + 9 band invariants = 13 inputs. Its output would be 5
constant coefficients + 11 band coefficients.

#### Eight bands and how they combine
- **The bands.** Eight unit-width shells, centred at 0.5, 1.5, …, 7.5, cover the neighbourhood out to r_c = 8. Each
  band a has its own moments `s_a, v_a, Q_a`.
- **Soft edges.** With hard shells, a neighbour crossing a shell boundary would jump from one band to the next, and
  the predicted velocities would jump with it. The model therefore replaces each hard shell by a tent weight
  `w_a(r) = max(0, 1 − |r − c_a|)`. The tent is 1 at the shell's centre and falls linearly to 0 at the neighbouring
  centres. The first tent stays at 1 below 0.5, and the last stays at 1 beyond 7.5. Each neighbour contributes to a
  band in proportion to its weight:

  ```
  s_a = Σ_k w_a(‖r_k‖)      v_a = Σ_k w_a(‖r_k‖) r̂_k      Q_a = Σ_k w_a(‖r_k‖) (r̂_k r̂_kᵀ − I/3)
  ```

  - A neighbour at distance r splits its weight between the two bands whose centres bracket r. Its weights always
    sum to 1, so every neighbour still counts exactly once overall.
  - The split varies linearly with r, so the features change continuously as a neighbour moves from one band to the
    next.
- **Inputs (76):** the 4 pair scalars, then the 9 invariants of each band side by side: 4 + 9·8 = 76.
  - A single MLP sees all of them, so the coefficient of a band-3 basis can depend on what is in band 1.
  - Bands interact only through the MLP. There are no cross-band invariants such as `v_a·v_b`.
- **Bases (93):** each band a contributes its own copy of the per-band bases, built from its own `s_a, v_a, Q_a`
  and with its own coefficients. The constants appear once. For example:

  ```
  ΔTT = c₁ I + c₂ ẑẑᵀ + Σ_{a=1..8} [ c_a1 Q_a + c_a2 S(ẑẑᵀQ_a) + c_a3 Alt(ẑ v_aᵀ) ]
  ```

  ΔRR has the same form with its own coefficients, and so do the TR/RT sums T1 and T2.

  | TT | RR | TR/RT class 1 | TR/RT class 2 | total |
  |---|---|---|---|---|
  | 2 + 3·8 = 26 | 26 | 1 + 2·8 = 17 | 3·8 = 24 | 93 |

- **Network:** the 76 scalars are standardised and go through an MLP 76 → 128 → 64 → 128 → 64 → 93 (Tanh).
  - Each output is divided by its basis tensor's RMS norm over the training set, so the raw outputs are O(1).
  - The last layer starts at zero, so an untrained model returns exactly the two-body answer.

#### Notes on the bases
- **The constants are the baseline.** Keeping only the constant bases gives back the b1 / two-body form exactly. Every
  band basis is a way for the neighbourhood's direction to enter.
- **`Alt(ẑ vᵀ)` makes TT non-symmetric.** The labels need this: their TT block is 31 % antisymmetric. Its symmetric
  partner `S(ẑ vᵀ)` is ẑ-odd and symmetric, which reciprocity forbids.
- **Why class 2.** In the labels, the TR and RT blocks differ by 80 %. Class-1 bases put the same matrix in both
  corners, so on their own they can fit only the average of the two, a floor of 40 % on the TR/RT error. Class 2 lets
  the corners differ.
  - The two-body block (and b1) has no class-2 term, because with no neighbours ẑ is the only vector, and every
    tensor built from ẑ alone is class 1.
- **Linear in the moments.** Every basis is linear in `v` and `Q`, which keeps the GPU assembly to
  coefficient-weighted sums of moments.

### Diagonal (`SelfBlockMoments`)
This corrects the particle's own block `M_tt` from its neighbours within 8. It uses the same construction with the
particle in place of the pair midpoint (`r_k = x_k − x_t`). There is no pair axis, so every invariant and basis is
built from the moments alone.
- **One band:** the same moments `s, v, Q`, now about the particle.
  - Scalar inputs (6): `s`, `‖v‖²`, `tr Q²`, `tr Q³`, `vᵀQv` and `‖Qv‖²`. All are true scalars, so they are invariant
    under reflections too.
  - Bases (11 coefficients):

    | sub-block | bases |
    |---|---|
    | TT, RR | `Q`, `v vᵀ`, `Q²`, `S(Q v vᵀ)` |
    | TR | `E(v)`, `E(Qv)`, `[Q, E(v)]` |
    | RT | `TRᵀ` (no coefficients of its own) |

- **Constants:** `I` in TT and in RR (2 coefficients). TR has no constant, because there is no isotropic rank-2
  pseudotensor.
- **Eight bands:** the tents are remapped to [2, 8] (width 0.75, centres 2.375 … 7.625), because no neighbour can be
  closer than 2. That gives 6·8 = 48 inputs and 2 + 11·8 = 90 coefficients (33 TT + 33 RR + 24 TR). The MLP is
  48 → 128 → 64 → 128 → 64 → 90 (Tanh).
- **Properties:**
  - Every TT/RR basis is symmetric and RT = TRᵀ, so the 6×6 block is symmetric and the grand mobility stays symmetric.
  - An isolated particle gets `TT = c₀I`, `RR = c₁I` and `TR = 0`.
  - It removes about 54 % of the diagonal residual.

### Shared choices
- **Pair cutoff 8:** pairs are corrected up to d ≤ 8 (b1 stops at 6), so `switch_dist = 8` and the two-body NN, not
  RPY, is the base out to 8. This shrinks the uncorrected far field that sets the error floor.
- **Training:** L1 loss on the 36 block entries ×6π, with Adam and a cosine schedule, batch 4096 and 100 epochs (about
  10 min on the 4060). The output head is zero-initialised, the inputs are standardised, and each coefficient is
  scaled by its basis's RMS norm.

## Results

**Validation and Fig 3.** Validation is PRMSE lin / ang % on held-out configurations. Fig 3 is the total PRMSE % at
N = 200, φ = 0.2 (random force and torque on every particle, against MFS truth).

| model | val lin / ang | Fig 3 |
|---|---|---|
| 2-body only | 15.9 / 37.5 | — |
| b1 as shipped (paper) | 8.97 / 22.1 | 15.0 |
| b1 retrained on the new dataset | 6.87 / 19.8 | 11.2 |
| **NeMO: moments model + diagonal (published)** | **3.15 / 8.29** | **7.01** |

The first three validation numbers are on pairs with d ≤ 6 from the three box families; NeMO's are on the pc8c split
(d ≤ 8, chains included). Compare across rows with the Fig 3 column, which is the same protocol for all.

**Other benchmarks (published model):**
- **Fig 3, all φ at N = 200:** 1.51 % at φ = 0.025, rising to 7.01 % at φ = 0.2. At N = 300, φ = 0.2 it is 9.72 %.
- **Fig 4 (φ = 0.2, mean over N = 20 … 200):** 5.17 % total.
- **Gravity, N = 200 (translational PRMSE, φ = 0.025 → 0.2):** NeMO 0.66 → 2.82 %, HIGNN 1.01 → 6.90 %, RPY
  1.13 → 7.74 %, Stokesian Dynamics as shipped 2.16 → 25.2 %. SD with lubrication turned off is better (0.08 → 0.77 %),
  but it is a dense O(N³) solve.
- **Fig 7, Wilson's three-sphere triangle:** the error in the base sphere's rotation at S = 2.1 is −2 % (SD −1.3 %). The
  mean deviation from Wilson over S ≥ 2.1 is 0.0012 (SD 0.0035).
- **GPU:** `gpu_nbody_moments.py` agrees with the CPU operator to about 1e-6. On an H200 at N = 1M, one apply takes
  559 ms and a two-drop step takes 0.44 s.

## Tried and not adopted; limits
- **Rejected alternatives:**
  - Truncated bands (5 knots out to 4.5, plus a saturating tail) cost 0.4–0.6 Fig 3 points.
  - Learned Bessel radial bands gained 0.3–0.5 points, judged not worth a new mechanism.
  - A 64-wide MLP and a reduced set of 5 invariants per band each cost about 0.05 points.
- **Error floor:** the remaining error, and its growth with N, comes from the uncorrected RPY far field beyond d = 8.
  A one-reflection FTS stresslet term removes most of it in tests, but it is not in the published stack; its treecode
  port is still pending.
- **Detailed reports:** `artifacts/nbody_v3_report.md` (the model), `artifacts/nbody_diag_report.md` (the diagonal),
  `artifacts/nbody_v2_retrain_report.md` (dataset, labels and accuracy harness) and `artifacts/mfs_batched_report.md`
  (the solver).
