# Training data for NeMO

*How the training data for all of NeMO's learned models are generated: the two-body network and the two
many-body corrections. For each, it covers the configurations, the ground-truth solver, the labels, and how the
data become training examples.*

---

## Summary

NeMO predicts the hydrodynamic mobility of many rigid spheres in Stokes flow: how every particle translates and
rotates in response to the forces and torques on all the others. The operator is built in layers:

- an exact isolated-sphere term;
- a two-body network trained on pairs of spheres;
- two learned **many-body corrections**: a *pair* correction, which adjusts the coupling of each nearby pair for
  the particles around it, and a *diagonal* correction, which adjusts each particle's own response for its
  neighbourhood;
- the Rotne–Prager–Yamakawa (RPY) approximation beyond 8 radii.

**Two kinds of data.** The self term is exact and needs no data. The two-body network learns from isolated pairs
of spheres. The many-body corrections learn from clusters of many spheres, because they must see how the presence
of other particles changes the hydrodynamic coupling within a pair. Both kinds of data are labelled by the same
ground-truth solver. The many-body corrections decide the operator's accuracy, and their data changed the most;
the rest of this summary is about them.

**Many-body data: the earlier approach.** Our first many-body models were trained on synthetic examples. One sphere (the target)
was fixed, a second sphere (the source) was placed at a random distance, and between one and ten further spheres
were scattered around the two. A random force and torque was applied to the source, and one expensive solve
returned a single quantity: the target's velocity. The neighbourhoods looked nothing like a suspension. There were
never more than ten neighbours and never a dense packing. Each solve supervised the model through only one
6-vector.

**Many-body data: the current approach.** For each configuration we now compute the **full grand mobility matrix**: the response
of every particle to a unit force or torque on every particle. That gives every pair block and every self block,
in both orientations, at once. The configurations are realistic clusters of 8 to 64 spheres. Most are uniform
random suspensions, and for diversity we also include near-contact grown clusters, jittered lattice patches and
quasi-linear chains. Training examples are extracted from the matrices using exactly the neighbourhood definition
the operator uses at inference time. Each label is the full $6\times6$ block the correction must supply, not a
single velocity. Retraining the earlier architecture on the new data alone reduced its error on dense random
suspensions (200 spheres, volume fraction 0.2) from 15.0 % to 11.2 %.

**Refinements.** Three further changes built on the same matrices:

- The corrected pair range was extended from 6 to 8 radii.
- The diagonal blocks, already contained in the matrices, became the labels for the diagonal correction.
- Quasi-linear chains were added after a 15-sphere chain test exposed a blind spot on exactly collinear
  arrangements. Adding them reduced the drag error on that test from 1.49 % to 0.24 %.

The result is a single dataset with a single training recipe and no reweighting of its parts.

### At a glance

| | |
|---|---|
| Ground truth (all models) | method of fundamental solutions, 234 collocation points and 204 Stokeslets per sphere |
| Self term | exact for spheres; no data |
| Two-body data | 40,000 isolated pairs at centre distances of about 2 to 8 radii, random loads on both spheres |
| Two-body labels | the velocity of one sphere of the pair; 20 % of the pairs held out |
| Many-body configurations | 62,448 clusters of 8–64 unit spheres, minimum surface gap 0.05 radii |
| Composition | 52 % of training pairs from uniform random suspensions; the rest from grown clusters, lattice patches and chains |
| Pair examples | 9.98 M pairs within 8 radii, each with its full neighbourhood |
| Particle examples | 1.21 M particles, each with its neighbourhood |
| Many-body labels | $6\times6$ residual mobility blocks left after the two-body term |
| Many-body held out | whole configurations, about 10 % of the pairs |

---

## 1. What is being learned

### 1.1 The mobility problem

$P$ rigid spheres of radius $a = 1$ sit in an unbounded fluid of viscosity $\mu = 1$. Write the generalised force on
particle $s$ as $\mathbf F_s = [\mathbf f_s; \boldsymbol\tau_s] \in \mathbb R^6$ (force, torque) and its generalised
velocity as $\mathbf U_t = [\mathbf u_t; \boldsymbol\omega_t]$. Stokes flow is linear, so

$$
\mathbf U_t \;=\; \sum_{s=1}^{P} \mathbf M_{ts}\,\mathbf F_s ,
\qquad
\mathbf M = \big[\mathbf M_{ts}\big]_{t,s=1}^{P} \in \mathbb R^{6P\times 6P},
$$

with each block split as

$$
\mathbf M_{ts} = \begin{pmatrix} \mathbf M^{\rm TT}_{ts} & \mathbf M^{\rm TR}_{ts} \\[2pt] \mathbf M^{\rm RT}_{ts} & \mathbf M^{\rm RR}_{ts} \end{pmatrix}.
$$

The exact $\mathbf M$ is symmetric positive definite, so $\mathbf M_{st} = \mathbf M_{ts}^{\mathsf T}$ (reciprocity).
For an isolated sphere it reduces to

$$
\mathbf M_0 = \begin{pmatrix} \dfrac{1}{6\pi}\mathbf I_3 & \mathbf 0 \\[4pt] \mathbf 0 & \dfrac{1}{8\pi}\mathbf I_3 \end{pmatrix}.
$$

### 1.2 How the operator decomposes $\mathbf M$

$$
\mathbf U_t \;=\;
\underbrace{\mathbf M_0\mathbf F_t}_{\text{self}}
\;+\; \sum_{\substack{s\neq t\\ d_{ts}\le 8}} \Big[\underbrace{\mathbf K^{\rm s}(\mathbf r_{ts})\,\mathbf F_t}_{\text{2-body self corr.}} + \underbrace{\mathbf K^{\rm t}(\mathbf r_{ts})\,\mathbf F_s}_{\text{2-body cross}}\Big]
\;+\; \sum_{\substack{s\neq t\\ d_{ts}\le 8}} \underbrace{\mathbf C_{ts}\,\mathbf F_s}_{\text{n-body pair}}
\;+\; \underbrace{\mathbf D_t\,\mathbf F_t}_{\text{n-body diagonal}}
\;+\; \sum_{d_{ts} > 8} \mathbf M^{\rm RPY}_{ts}\,\mathbf F_s ,
$$

where $\mathbf r_{ts} = \mathbf x_s - \mathbf x_t$ and $d_{ts} = |\mathbf r_{ts}|$.

- $\mathbf K^{\rm s}$ and $\mathbf K^{\rm t}$ come from the two-body network, trained on isolated pairs (section 6).
  $\mathbf K^{\rm t}$ is the cross block: the velocity of $t$ due to a load on $s$. $\mathbf K^{\rm s}$ is the change
  in $t$'s own mobility caused by the presence of $s$.
- $\mathbf C_{ts}$ is the **pair correction**. It depends on the pair *and* its neighbourhood, and is reciprocal by
  construction: $\mathbf C_{st} = \mathbf C_{ts}^{\mathsf T}$. It is applied only to pairs that have at least one
  neighbour.
- $\mathbf D_t$ is the **diagonal correction**. It depends on particle $t$'s neighbourhood and is symmetric by
  construction.

The data supply targets for every learned term: $\mathbf K^{\rm s}$ and $\mathbf K^{\rm t}$ (the two-body network),
and $\mathbf C_{ts}$ and $\mathbf D_t$ (the many-body corrections). The self term $\mathbf M_0$ is exact and needs
none.

### 1.3 The labels

Each learned term has its own label. The two-body label is a velocity. The many-body labels are residual blocks,
defined relative to the trained two-body network. The layers are therefore trained in order: the two-body network
first, then the many-body corrections.

**Two-body label.** Two spheres are isolated in the fluid: sphere 1 at the origin and sphere 2 at $\mathbf r$. Both
carry random loads $\mathbf F_1, \mathbf F_2$, and the label is the velocity $\mathbf U_1$ of sphere 1 computed
with MFS. The network is fitted through the same decomposition the operator uses, with the exact self term added
analytically:

$$
\widehat{\mathbf U}_1 = \mathbf M_0\mathbf F_1 + \mathbf K^{\rm s}(\mathbf r)\,\mathbf F_1 + \mathbf K^{\rm t}(\mathbf r)\,\mathbf F_2 .
$$

$\mathbf K^{\rm s}$ thus learns the pair's self block minus $\mathbf M_0$, and $\mathbf K^{\rm t}$ learns its cross
block. Each example supplies only one velocity, so the blocks are learned indirectly, across many random loads.

**Pair label.** For every unordered pair $t < s$ with $d_{ts} \le 8$:

$$
\mathbf R_{ts} \;=\; \tfrac12\big(\mathbf M_{ts} + \mathbf M_{st}^{\mathsf T}\big) \;-\; \mathbf K^{\rm t}(\mathbf r_{ts}).
$$

The symmetrisation averages out the small asymmetry that the numerical solution leaves in $\mathbf M$ (section 2).
The median relative block asymmetry is $4\times10^{-5}$ in uniform suspensions and $9\times10^{-5}$ in near-contact
clusters, with 99th percentiles of $4.6\times10^{-4}$ and $2.5\times10^{-3}$. Because the pair correction is
reciprocal, one example per unordered pair carries all the information.

**Diagonal label.** For every particle $t$:

$$
\boldsymbol\Delta_t \;=\; \mathbf M_{tt} \;-\; \mathbf M_0 \;-\; \sum_{\substack{s\neq t\\ d_{ts}\le 8}} \mathbf K^{\rm s}(\mathbf r_{ts}),
\qquad
\text{label} = \tfrac12\big(\boldsymbol\Delta_t + \boldsymbol\Delta_t^{\mathsf T}\big).
$$

Both many-body labels remove exactly what the operator already supplies, computed the same way the operator
computes it. Two consequences follow:

- The diagonal label removes the two-body self corrections out to 8 radii. The diagonal correction is therefore
  consistent only with an operator that also applies them out to 8 radii and switches to RPY there.
- The labels are defined relative to a particular two-body network. Changing that network means recomputing the
  labels and retraining both corrections.

---

## 2. Ground truth: the method of fundamental solutions

Every label comes from the method of fundamental solutions (MFS). Each sphere's surface carries a set of
collocation points $\mathbf b_n$. The flow it creates is represented by point forces (Stokeslets) $\mathbf f_m$
placed at points $\mathbf y_m$ inside it. The strengths are chosen so that at every collocation point the total
flow from all spheres equals that sphere's rigid-body motion:

$$
\sum_{q=1}^{P}\sum_{m}\mathbf G\big(\mathbf b^{(p)}_n - \mathbf y^{(q)}_m\big)\,\mathbf f^{(q)}_m
= \mathbf V_p + \boldsymbol\Omega_p\times\big(\mathbf b^{(p)}_n - \mathbf x_p\big),
\qquad
\mathbf G(\mathbf r) = \frac{1}{8\pi}\left(\frac{\mathbf I}{|\mathbf r|} + \frac{\mathbf r\mathbf r^{\mathsf T}}{|\mathbf r|^3}\right).
$$

Each sphere's Stokeslets also sum to its prescribed force and torque. Interactions between all spheres are summed
exactly, with no cutoff. A unit load on one force or torque component of one particle gives one column of
$\mathbf M$, so the $6P$ unit loads give the whole grand mobility matrix of a configuration.

**Fidelity.** Training labels use 234 collocation points and 204 Stokeslets per sphere. Evaluation truths use a
finer discretisation (486 and 425). On an isolated sphere, MFS reproduces the exact Stokes mobility $\mathbf M_0$ to
$2\times10^{-7}$ at the training resolution and $3\times10^{-8}$ at the evaluation resolution. The linear systems
are solved well below that level, so the accuracy of the labels is set by the discretisation.

**Weakness: nearly touching spheres.** The error grows as two surfaces approach, because a fixed set of
collocation points resolves the thin gap between them less and less well. One symptom is that the computed
$\mathbf M$ is no longer exactly symmetric, as the true mobility must be. The relative asymmetry
$\|\mathbf M - \mathbf M^{\mathsf T}\| / \|\mathbf M\|$ is about $1.5\times10^{-3}$ at surface gap 0.05,
$6\times10^{-4}$ at gap 0.1, and below $4\times10^{-5}$ from gap 0.3 on. The many-body data therefore never go below
gap 0.05, and the pair labels are symmetrised (section 1.3). The two-body data come slightly closer: most pairs
stop at gap 0.04, and a few reach 0.015. The learned operator is not trained for closer approaches.

---

## 3. Configurations

The two-body network is trained on isolated pairs of spheres (section 6). The many-body corrections are trained on
clusters, described here.

Every cluster consists of $P$ unit spheres ($8 \le P \le 64$) with a minimum surface gap of 0.05 radii.

**Uniform random suspensions make up most of the data.** Spheres are placed by random sequential addition in a
cube whose edge $L = (4\pi P / 3\varphi)^{1/3}$ sets the volume fraction $\varphi$. The volume fraction ranges from
0.025 to 0.25, and the minimum gap is 0.1. These suspensions supply 52 % of the training pairs.

**Other distributions, for diversity.** We deliberately add three other distributions, each covering a regime the
uniform suspensions sample poorly:

- clusters grown sphere by sphere at a fixed near-contact gap;
- jittered simple-cubic lattice patches, resembling a sedimenting drop;
- quasi-linear chains, including exactly collinear ones.

In total there are 62,448 configurations, containing 9.98 M pairs within 8 radii and 1.21 M particles.

---

## 4. From configurations to training examples

For the two-body network, each solve is one training example (section 6). For the many-body corrections, examples
are extracted from each cluster's grand mobility matrix as follows.

### 4.1 Pair examples

The examples are every unordered pair $t < s$ with $d_{ts} \le 8$. The neighbourhood of a pair is every other
sphere within 8 radii of the pair's **midpoint**:

$$
\mathcal N_{ts} = \Big\{\,k \notin \{t, s\} \;:\; \big|\mathbf x_k - \tfrac12(\mathbf x_t + \mathbf x_s)\big| \le 8 \,\Big\}.
$$

All neighbours are kept, with no cap on their number. Neighbourhoods hold 24 spheres on average (median 22, 95th
percentile 47, maximum 62). Pairs with no neighbours (0.2 %) are excluded, because the operator does not correct
them. Training and inference use the same neighbourhood definition. This matters: a model given neighbourhoods
unlike those it was trained on loses accuracy measurably.

### 4.2 Particle examples

For the diagonal correction, the examples are every particle together with all spheres within 8 radii of it.
Particles with no neighbours are kept: the operator evaluates every particle, so the correction must be anchored
at zero for an empty neighbourhood.

### 4.3 Held-out data

The split is at the level of whole configurations, so no pair or particle of a held-out configuration is ever seen
in training. The held-out set comprises 6,895 configurations, containing 1.0 M pairs (10 % of all pairs).

---

## 5. Many-body features and training

The two-body network's features and training are described in section 6.

### 5.1 Pair features: band moments about the midpoint

With $\mathbf r_k = \mathbf x_k - \tfrac12(\mathbf x_t + \mathbf x_s)$, $r_k = |\mathbf r_k|$ and
$\hat{\mathbf r}_k = \mathbf r_k / r_k$, eight overlapping unit-width tent bands centred at
$c_a = a + \tfrac12$ ($a = 0,\dots,7$) form a partition of unity on $[0,\infty)$:

$$
w_a(r) = \max\big(0,\; 1 - |r - c_a|\big),\qquad w_0(r) = 1 \text{ for } r \le c_0,\qquad w_7(r) = 1 \text{ for } r \ge c_7 .
$$

The per-band moments are a scalar count, a vector and a symmetric traceless tensor:

$$
s_a = \sum_{k\in\mathcal N_{ts}} w_a(r_k),\qquad
\mathbf v_a = \sum_{k\in\mathcal N_{ts}} w_a(r_k)\,\hat{\mathbf r}_k,\qquad
\mathbf Q_a = \sum_{k\in\mathcal N_{ts}} w_a(r_k)\Big(\hat{\mathbf r}_k\hat{\mathbf r}_k^{\mathsf T} - \tfrac13\mathbf I\Big).
$$

The overlap between bands makes the features, and therefore the predicted velocities, continuous as a neighbour
moves from one band to the next. The bands deliberately do not vanish beyond 8 radii: the neighbourhood is limited
by its definition (section 4.1), and some neighbours lie farther than 8 radii from the midpoint.

From the pair axis $\hat{\mathbf z} = -\mathbf r_{ts}/d_{ts}$ and the moments, the model forms 72 scalars that are
invariant under rotation and under exchanging $t$ and $s$, 9 per band:

$$
s_a,\ |\mathbf v_a|^2,\ (\hat{\mathbf z}\cdot\mathbf v_a)^2,\ \hat{\mathbf z}^{\mathsf T}\mathbf Q_a\hat{\mathbf z},\ |\mathbf Q_a\hat{\mathbf z}|^2,\ \operatorname{tr}\mathbf Q_a^2,\ \operatorname{tr}\mathbf Q_a^3,\ \mathbf v_a^{\mathsf T}\mathbf Q_a\mathbf v_a,\ (\hat{\mathbf z}\cdot\mathbf v_a)(\hat{\mathbf z}^{\mathsf T}\mathbf Q_a\mathbf v_a).
$$

Together with four functions of the pair distance, these feed a multilayer perceptron
(76 → 128 → 64 → 128 → 64 → 93). Its 93 outputs are coefficients of analytic tensor bases built from
$\hat{\mathbf z}$, $\mathbf v_a$ and $\mathbf Q_a$, which makes the correction equivariant under rotations and
reflections, and reciprocal, by construction:

- 26 bases for each of the TT and RR blocks;
- 17 bases written identically into both coupling corners (TR and RT);
- 24 bases written into the two corners with opposite signs.

The last class unties the two coupling corners. The labels require this: their TR and RT blocks differ by 80 %,
and a model that ties them is left with an error floor of about 40 % in those blocks.

### 5.2 Diagonal features

The diagonal correction uses the same moments, taken about the particle itself ($\mathbf r_k = \mathbf x_k - \mathbf x_t$),
on eight tent bands of width 0.75 covering $[2, 8]$. From them come 48 rotation-invariant scalars, and the outputs
multiply 33 TT, 33 RR and 24 TR bases. The block is assembled so that $\mathbf D_t$ is symmetric by construction.

### 5.3 Loss and training

Both corrections are trained with an L1 loss over the 36 block entries, scaled by $6\pi$ so that the entries are
of order one relative to the isolated-sphere mobility:

$$
\mathcal L = \frac{1}{36\,B}\sum_{i\in\mathcal B}\ \sum_{j,k=1}^{6}\Big|\,6\pi\,\big(\widehat{\mathbf C}_i - \mathbf R_i\big)_{jk}\Big| ,
$$

with $\widehat{\mathbf D}_t$ and the symmetrised $\boldsymbol\Delta_t$ in place of $\widehat{\mathbf C}_i$ and
$\mathbf R_i$ for the diagonal correction.

The optimiser is Adam with learning rate $10^{-3}$, cosine decay, batches of 4,096 and 100 epochs, about ten
minutes per model on a single consumer GPU. Inputs are standardised with statistics from a training subsample.
Neither the configuration distributions nor the individual blocks are reweighted; we tried both, and neither
helped.

### 5.4 Error measures

- **Block error:** the relative Frobenius error of $\mathbf K^{\rm t} + \widehat{\mathbf C}$ against
  $\tfrac12(\mathbf M_{ts} + \mathbf M_{st}^{\mathsf T})$, overall and per block.
- **Velocity error:** a fixed random unit force and torque on the source. We report the relative L2 error of the
  resulting translational and rotational velocities, $(\mathbf K^{\rm t} + \widehat{\mathbf C})\mathbf F$ against
  $\mathbf M_{ts}\mathbf F$, over all held-out pairs.
- **Capture:** the fraction of the residual removed, $1 - \|\widehat{\mathbf C} - \mathbf R\| / \|\mathbf R\|$.

---

## 6. Self term and two-body network: data and training

**Self term.** For spheres this is the exact isolated-sphere mobility $\mathbf M_0$, so no data are needed. A
non-spherical particle would need its own isolated-particle data from the same solver.

**Two-body network.**
- **Data:** 40,000 isolated pairs. In each, the second sphere is placed in a random direction at a centre distance
  $d \in [2.04, 8]$, drawn from a linearly decaying density that is twice as likely at the near end as at the far
  end:

  $$
  d = d_{\min} + \big(2 - \sqrt{4 - 3u}\big)(d_{\max} - d_{\min}),\qquad u \sim U(0,1).
  $$

  Random unit-direction forces and torques, scaled by $6\pi$, act on both spheres. The label is defined in
  section 1.3 and computed with MFS at the training resolution.
- **Model:** two networks, one for $\mathbf K^{\rm s}$ and one for $\mathbf K^{\rm t}$. Each maps the pair distance
  to five scalar functions, which multiply the tensor bases $\hat{\mathbf d}\hat{\mathbf d}^{\mathsf T}$,
  $\mathbf I - \hat{\mathbf d}\hat{\mathbf d}^{\mathsf T}$ and $\boldsymbol\epsilon\cdot\hat{\mathbf d}$.
  $\mathbf K^{\rm s}$ is symmetric by construction.
- **Held out:** 20 % of the pairs, chosen at random.
- **Training:** an L1 loss on the velocity, plus a penalty that discourages negative eigenvalues in
  $\mathbf K^{\rm t}$ and in $\mathbf K^{\rm s} + \mathbf K^{\rm t}$. The optimiser is Adam with learning rate
  $3\times10^{-3}$, cosine decay, batches of 256 and 400 epochs.
- **Accuracy:** on a separate set of 28,000 MFS pairs, the cross block's median sample error is about 0.02 %.

---

## 7. Evaluation data

None of the following is used for training.

- **Held-out two-body pairs** (section 6), and a separate set of 28,000 isolated pairs for the two-body network.
- **Held-out configurations** (section 4.3), scored against their own grand mobility matrices.
- **Random suspensions**, which are deliberately not drawn from the training distributions: they are larger and
  use their own random seeds. Spheres are placed uniformly at random in a cube at volume fractions 0.025–0.2, with
  20 to 300 spheres for the main accuracy studies and up to 30,000 for the large-system study. Every sphere carries
  a random unit-direction force and torque. A sedimentation variant instead applies the same force to every sphere,
  with no torques.
- **Truth for the suspensions:** MFS at the finer evaluation resolution. For the largest systems, MFS accelerated
  by a treecode, again with no interaction cutoff.

---

## 8. What the new many-body data changed

### 8.1 Earlier and current datasets

| | earlier dataset | current dataset |
|---|---|---|
| unit of data | one example = one target velocity from one solve | one configuration = full $6P\times6P$ matrix; examples extracted afterwards |
| geometry | a target, a forced source, and 1–10 neighbours placed around them, biased towards points close to both | realistic clusters, with every particle present |
| neighbourhood seen by the model | at most 10 spheres, synthetic | every sphere within 8 radii of the pair midpoint (mean 24, up to 62) |
| label | one velocity under one random load | full $6\times6$ residual block, plus the diagonal residual |
| corrected pair range | up to 6 radii | up to 8 radii |
| held-out unit | individual examples | whole configurations |
| size | 49,400 examples | 62,448 configurations → 9.98 M pairs and 1.21 M particles |

### 8.2 Effect on accuracy

- **Same architectures, new data.** We retrained each architecture on the new data and scored both versions on
  the same held-out configurations. Translational velocity error fell from 8.8 % to 6.9 % for the earlier
  architecture, and from 7.5 % to 4.5 % for the moments architecture (both with at most ten neighbours).
- **Dense random suspensions** (200 spheres, volume fraction 0.2): retraining the earlier architecture on the new
  data alone took its error from 15.0 % to 11.2 %.
- **Chains:** adding quasi-linear chains reduced the drag error on a 15-sphere chain from 1.49 % to 0.24 %.
- **The current corrections:** the pair correction leaves 3.2 % (translation) and 8.3 % (rotation) velocity error
  on held-out pairs within 8 radii. The diagonal correction removes 54 % of the diagonal residual.

### 8.3 What the data reveal

- **The two-body term misses much of the rotational coupling.** In uniform suspensions it leaves 14 % of the
  translational coupling but 38–45 % of the rotation-related blocks. The many-body corrections therefore matter
  most for rotation.
- **There is a limit to any finite-range correction.** Substituting the exact residuals into the operator shows
  that even a perfect correction of all pairs within 8 radii leaves 1.7 % (volume fraction 0.1) and 2.7 % (0.2)
  error on these clusters. The remainder is the interaction between pairs farther apart than 8 radii, which is left
  to RPY.

---

## Paper instructions

*From the author, for when this material goes into the paper.*

### General (2026-10-29)

> This is a scientific discussion of how the dataset was generated, written for a general reader. It must not
> contain folder paths, file names or any other internal implementation details.

### Dataset families (2026-10-29)

> Minimize the discussion of the four dataset families. Mention them, but do not dwell on them. Say that the
> majority of the dataset is uniform configurations, and that, for diversity's sake, we deliberately also used
> other distributions; then briefly name those distributions.

How to apply it:

- Give the families one or two sentences, with no parameter grids and no per-family tables (section 3 follows this).
- Name the other distributions in a phrase each: near-contact clusters grown at a fixed gap, jittered lattice
  patches, and quasi-linear chains.
- **State "majority" in terms of training pairs, not configurations.** Uniform configurations are 52 % of the
  9.98 M training pairs, but only 29 % of the 62,448 configurations. The grown clusters are smaller (at most 32
  spheres), so they are 57 % of the configurations and 35 % of the pairs. For the diagonal correction's
  per-particle examples, uniform is 41 % and grown 43 %, so "majority" does not hold there.
- Suggested wording: *"The majority of the training pairs (52 %) come from uniform random configurations; for
  diversity, we also include near-contact clusters grown at a fixed gap, jittered lattice patches, and quasi-linear
  chains."*

### Ground truth (2026-10-29)

> Definitely mention the method of fundamental solutions as the ground truth, perhaps with a word on its fidelity,
> or a quick mention of its weakness for really close particles, but do not dwell on it. Things like the batched
> solver are internal implementation details that do not interest a reader of a scientific paper.

How to apply it:

- At most a short paragraph: what MFS is (Stokeslets inside each sphere, rigid-body motion enforced at surface
  collocation points), and that the full grand mobility matrix of each configuration is computed from unit loads.
- Optionally one sentence on fidelity: the isolated sphere is reproduced to $2\times10^{-7}$.
- Optionally one sentence on the weakness: accuracy degrades as surfaces nearly touch, so the training data stop
  at a surface gap of 0.05.
- Leave out how the solver is implemented: the iterative method, hardware, numerical precision, convergence
  criteria and timings.
- Suggested wording: *"Ground-truth mobility matrices are computed with the method of fundamental solutions,
  which represents each sphere by Stokeslets placed inside it and enforces rigid-body motion at collocation points
  on its surface; it reproduces the single-sphere mobility to $2\times10^{-7}$. Its accuracy degrades as surfaces
  nearly touch, so our configurations keep a minimum surface gap of 0.05 radii."*
