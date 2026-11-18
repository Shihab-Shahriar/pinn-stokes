// Build the NeMO paper-update deck.
// Usage: NODE_PATH=<dir with node_modules/pptxgenjs> node build_deck.js [out.pptx]
// Assets come from render_assets.sh (equations + old/new figures in ./assets).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const A = (f) => path.join(HERE, "assets", f);
const OUT = process.argv[2] || path.join(HERE, "..", "nemo_paper_updates_2026-09-24.pptx");

// Palette
const INK = "14213D";
const TEAL = "0F7C8C";
const REF = "3F6FB0";
const OLD = "C4561A";
const MUTED = "5B6576";
const CARD = "EEF4F6";
const CARD_OLD = "FBEFE8";
const HIGNN = "7A4BA0";
const RPYC = "8C95A3";
const SDFF = "2E8B57";
const HEAD = "Cambria";
const BODY = "Calibri";
const N_SLIDES = 11;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "NeMO paper: what changed";

// ---------- helpers ----------
function pngSize(p) {
  const b = fs.readFileSync(p);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// Place an image inside the box (x, y, w, h), preserving its aspect ratio.
function fit(slide, file, x, y, w, h, align = "center", valign = "top") {
  const { w: iw, h: ih } = pngSize(A(file));
  const ar = iw / ih;
  let ww = w, hh = w / ar;
  if (hh > h) { hh = h; ww = h * ar; }
  const xx = align === "left" ? x : align === "right" ? x + w - ww : x + (w - ww) / 2;
  const yy = valign === "top" ? y : valign === "bottom" ? y + h - hh : y + (h - hh) / 2;
  slide.addImage({ path: A(file), x: xx, y: yy, w: ww, h: hh });
  return { x: xx, y: yy, w: ww, h: hh };
}

const nb = (v) => v.replace(/ %/g, "\u00A0%");
function text(slide, t, o) {
  t = typeof t === "string" ? nb(t) : t.map((r) => Object.assign({}, r, { text: nb(r.text) }));
  slide.addText(t, Object.assign({
    isTextBox: true, margin: 0, fontFace: BODY, fontSize: 14, color: INK, valign: "top",
  }, o));
}

function card(slide, x, y, w, h, color = CARD) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, fill: { color }, line: { type: "none" }, rectRadius: 0.1,
  });
}

function pill(slide, label, x, y, color, w) {
  const ww = w || 0.16 + label.length * 0.085;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w: ww, h: 0.3, fill: { color }, line: { type: "none" }, rectRadius: 0.15,
  });
  text(slide, label, {
    x, y, w: ww, h: 0.3, fontSize: 10.5, bold: true, color: "FFFFFF", align: "center",
    valign: "middle", charSpacing: 1,
  });
  return ww;
}

// Stat card: big number over a short label.
function stat(slide, x, y, w, h, big, label, color = TEAL, fill = CARD, bigSize = 26) {
  card(slide, x, y, w, h, fill);
  const parts = big.split(" → ");
  const runs = parts.length === 2
    ? [{ text: parts[0] }, { text: " → ", options: { fontFace: BODY } }, { text: parts[1] }]
    : [{ text: big }];
  text(slide, runs, { x: x + 0.2, y: y + 0.14, w: w - 0.4, h: 0.55, fontSize: bigSize, bold: true, color, fontFace: HEAD, valign: "middle" });
  text(slide, label, { x: x + 0.2, y: y + 0.74, w: w - 0.4, h: Math.max(0.3, h - 0.84), fontSize: 12, color: INK });
}

function header(slide, kicker, title, n) {
  slide.background = { color: "FFFFFF" };
  text(slide, kicker, { x: 0.6, y: 0.32, w: 8, h: 0.28, fontSize: 11.5, bold: true, color: TEAL, charSpacing: 3 });
  text(slide, title, { x: 0.6, y: 0.6, w: 12.1, h: 0.62, fontSize: 28, bold: true, color: INK, fontFace: HEAD, valign: "middle" });
  text(slide, `${n} / ${N_SLIDES}`, { x: 11.9, y: 7.08, w: 0.83, h: 0.25, fontSize: 10, color: MUTED, align: "right" });
}

function footnote(slide, t, y = 6.9) {
  text(slide, t, { x: 0.6, y, w: 11.2, h: 0.42, fontSize: 10.5, color: MUTED, italic: true, valign: "middle" });
}

// ---------- 1. Title ----------
{
  const s = pres.addSlide();
  s.background = { color: INK };
  text(s, "NEMO · PAPER REVISION UPDATE", { x: 0.8, y: 1.55, w: 7.5, h: 0.35, fontSize: 13, bold: true, color: "7FD1D8", charSpacing: 4 });
  text(s, "What changed in the NeMO paper", { x: 0.8, y: 2.0, w: 7.6, h: 1.7, fontSize: 44, bold: true, color: "FFFFFF", fontFace: HEAD, valign: "top" });
  text(s, [
    { text: "Equations (Eq 10) · new n-body data and moments v3", options: { breakLine: true } },
    { text: "Accuracy vs SD and HIGNN · Fig 7 and a new Fig 9 · H200 performance" },
  ], { x: 0.8, y: 3.95, w: 7.6, h: 0.9, fontSize: 17, color: "CADCE6", paraSpaceAfter: 4 });
  text(s, "24 September 2026", { x: 0.8, y: 5.6, w: 5, h: 0.35, fontSize: 14, color: "9FB3C8" });
  // Motif: a ring of five spheres (the Fig 9 candidate geometry)
  const cx = 10.25, cy = 3.75, R = 1.55, r = 0.62;
  for (let k = 0; k < 5; k++) {
    const t = -Math.PI / 2 + (2 * Math.PI * k) / 5;
    s.addShape(pres.shapes.OVAL, {
      x: cx + R * Math.cos(t) - r, y: cy + R * Math.sin(t) - r, w: 2 * r, h: 2 * r,
      fill: { color: k === 0 ? TEAL : "1F3A5F" }, line: { color: "7FD1D8", width: 1.5 },
    });
  }
  s.addNotes(
    "Summary of the revision work since the submitted version, in paper order: equations, the n-body model (data + moments v3), " +
    "accuracy (Figs 2-3, SD and HIGNN), validation (Fig 7, Fig 9 candidate), and H200 two-drop timing.\n" +
    "Sources: pinn-stokes artifacts (nbody_v3_report, nbody_diag_report, mfs_batched_report, sd_comparison_report, " +
    "hignn_comparison_report, ring_array_report, h200_v3_timing_report), data/paper_accuracy_v2.csv, and the ~/nemo working tree as of 2026-09-24.\n" +
    "Model called 'NeMO v3' throughout = moments v3 pair model (nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c) + learned diagonal (nbody_diag_v2_pc8c), all learned terms to r = 8."
  );
}

// ---------- 2. Eq 10 ----------
{
  const s = pres.addSlide();
  header(s, "EQUATIONS", "Eq 10: every term of the decomposition is now live", 2);
  // Submitted equation
  pill(s, "SUBMITTED · EQ 6", 0.6, 1.45, OLD, 1.85);
  fit(s, "eq_old.png", 2.65, 1.3, 9.9, 0.72, "left", "middle");
  // Current equation
  pill(s, "NOW · EQ 10", 0.6, 2.4, TEAL, 1.45);
  fit(s, "eq10.png", 0.6, 2.85, 6.3, 3.3, "left", "top");
  text(s, "The LaTeX of Eq 10 has not changed since the first commit; what sits behind its terms has.", {
    x: 0.6, y: 6.25, w: 6.3, h: 0.5, fontSize: 12, italic: true, color: MUTED,
  });
  // Term annotations
  const rows = [
    ["sym_m1.png", "Isolated sphere", "Analytic; unchanged.", INK, false],
    ["sym_ms2.png", "2-body self block", [{ text: "Now carries translation–rotation coupling C" }, { text: "s", options: { subscript: true } }, { text: " (Eq 19)." }], REF, false],
    ["sym_msn.png", "Many-body self block", "Was dropped as higher order → now a learned per-particle diagonal.", TEAL, true],
    ["sym_mt2.png", "2-body cross block", "Same pair NN, now applied out to r = 8 (was 6); RPY beyond.", REF, false],
    ["sym_mtn.png", "Many-body cross block", "b1 MLP on ≤ 10 neighbours → moments v3 on all neighbours within 8.", TEAL, true],
  ];
  const x0 = 7.3, w0 = 5.43, rh = 0.82, gap = 0.1;
  rows.forEach(([img, name, desc, col, strong], i) => {
    const y = 2.4 + i * (rh + gap);
    card(s, x0, y, w0, rh, strong ? "E3F1F2" : CARD);
    fit(s, img, x0 + 0.15, y + 0.12, 0.72, rh - 0.24, "center", "middle");
    text(s, name, { x: x0 + 1.05, y: y + 0.08, w: w0 - 1.2, h: 0.28, fontSize: 13, bold: true, color: col });
    text(s, desc, { x: x0 + 1.05, y: y + 0.36, w: w0 - 1.2, h: 0.42, fontSize: 12, color: INK });
  });
  s.addNotes(
    "Eq 10 is label eq:nemo-diagonal-offdiagonal-split (sections/02-methodology.tex, lines 202-237). Its LaTeX is byte-identical to the first commit (f8c9c84); " +
    "what changed is the model behind each term.\n" +
    "Submitted version (nemo_old.tex, eq:final): alpha_1 F_i + sum[f_s F_i + f_t F_j] + sum f_nb F_j - no many-body self term at all.\n" +
    "Colour code: teal = a new learned model behind the term; blue = refined; dark = unchanged.\n" +
    "Stale text to fix: line 240 says 'We omit the many-body self term m_s^(n) ... O(r^-7)' - no longer true; Eq 14 (M_ii without m_s^(n)); " +
    "the features section (lines 436-525: 10-dim per-neighbour descriptor, K_max = 10, 114-dim input) still describes the old b1 model, not moments v3; " +
    "line 321 still says the NN gives no gain over RPY beyond 6a."
  );
}

// ---------- 3. Inside the terms ----------
{
  const s = pres.addSlide();
  header(s, "EQUATIONS", "Inside the terms", 3);
  pill(s, "LEARNED PAIR RANGE 6 → 8 RADII", 9.95, 0.72, REF, 2.78);
  const cells = [
    ["Many-body cross block: split TR / RT corners (moments v3)", TEAL, "eq_v3block.png",
      [{ text: "In the labels |TR − RT| / |TR| = 0.80, so tying RT = TR leaves a 40 % floor on the corner residual. Reciprocity only needs TR" },
        { text: "ji", options: { subscript: true } }, { text: " = (RT" }, { text: "ij", options: { subscript: true } }, { text: ")" },
        { text: "T", options: { superscript: true } }, { text: "." }]],
    ["Many-body self block: learned per-particle diagonal", TEAL, "eq_diag.png",
      "Symmetric by construction (90 coefficients on analytic bases); removes about 54 % of the diagonal residual on validation."],
    ["2-body self block: translation–rotation coupling (Eq 19)", REF, "eq19.png",
      [{ text: "Two-sphere self blocks do couple force to rotation; opposite signs keep M" }, { text: "ii", options: { subscript: true } }, { text: " symmetric." }]],
    ["Far field: degree-7 barycentric treecode (Eq 21)", REF, "eq21.png",
      "Replaces the 2nd-order Taylor multipole; widebvh GPU treecode, MAC 0.8, fp32 fast path on consumer GPUs."],
  ];
  const W = 5.93, H = 2.62;
  cells.forEach(([title, col, img, why], i) => {
    const x = 0.6 + (i % 2) * (W + 0.27), y = 1.45 + Math.floor(i / 2) * (H + 0.23);
    card(s, x, y, W, H);
    text(s, title, { x: x + 0.22, y: y + 0.15, w: W - 0.44, h: 0.32, fontSize: 14, bold: true, color: col });
    fit(s, img, x + 0.22, y + 0.55, W - 0.44, 1.3, "center", "middle");
    text(s, why, { x: x + 0.22, y: y + 1.95, w: W - 0.44, h: 0.6, fontSize: 12, color: INK });
  });
  s.addNotes(
    "(a) Moments v3: class-1 tensors satisfy T(-z) = +T(z)^T and sit in both corners; class-2 tensors satisfy T(-z) = -T(z)^T and go in as TR = +T, RT = -T. " +
    "Class-2 bases per band: E(v_a), (z.v_a)E(z), [E(z), Q_a]. They replace v2's 24 quadratic bases, so the size is unchanged (93 coefficients). " +
    "The 2-body block has no class-2 term because z is its only vector - that is where the RT = TR tie was inherited from (Eq 17).\n" +
    "(b) SelfBlockMoments: 8 tent bands on [2, 8] (width 0.75), 48 invariants, 33 TT + 33 RR + 24 TR bases, assembly [TT TR; TR^T RR]. " +
    "Label = M_ii - m1 - sum over d <= 8 of m_s^(2), so it must run with pair_cutoff = switch_dist = 8. Validation capture 53.9 %.\n" +
    "(c) Eq 19 added in commit d7cfbdd (two-sphere self blocks have neighbour-mediated TR coupling).\n" +
    "(d) Eq 21 changed in 767185f: I_p = degree-p barycentric Lagrange particle-cluster interpolant, p = 7.\n" +
    "Pair range 6 -> 8: Fig 3 phi = 0.2 N = 200 went 9.08 -> 7.41 %; the floor of a perfect pairwise correction dropped 4.08 -> 2.69 %."
  );
}

// ---------- 4. Training data ----------
{
  const s = pres.addSlide();
  header(s, "N-BODY", "New n-body training data: full grand-mobility matrices", 4);
  const sw = 2.86, sg = 0.23, sy = 1.45, sh = 1.4;
  stat(s, 0.6, sy, sw, sh, "56,048", "configurations, each with its full 6P × 6P mobility matrix");
  stat(s, 0.6 + (sw + sg), sy, sw, sh, "12.7 M", "ordered pairs within 6 radii (19.8 M within 8)");
  stat(s, 0.6 + 2 * (sw + sg), sy, sw, sh, "4.4 GB", "BatchedMFS in fp64 on 4 × H200, about 4.5 GPU-hours");
  stat(s, 0.6 + 3 * (sw + sg), sy, sw, sh, "49,400", "published dataset rows (≤ 10 neighbours, source-only forcing)", OLD, CARD_OLD);

  // Family table
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: INK } } });
  const rows = [
    [hdr("Family"), hdr("Configs"), hdr("Pairs ≤ 8"), hdr("Geometry")],
    ["uniform", "17,840", "10.4 M", "random packing, φ 0.025–0.25, P 16–64"],
    ["grown", "35,328", "7.1 M", "cluster growth at gap δ 0.05–1"],
    ["lattice", "2,880", "2.3 M", "jittered cubic patch, φ 0.05–0.15"],
    [{ text: "chain (new)", options: { bold: true, color: TEAL } }, "6,400", "0.19 M", "near-collinear, gaps 2.1–8: fixes the Fig 6 chain cliff"],
  ];
  s.addTable(rows, {
    x: 0.6, y: 3.2, w: 7.0, colW: [1.25, 0.95, 1.0, 3.8], fontFace: BODY, fontSize: 12, color: INK,
    border: { type: "solid", pt: 0.75, color: "D5DEE5" }, rowH: 0.4, valign: "middle", margin: [0.04, 0.1, 0.04, 0.1],
  });
  text(s, "Pairs counted as ordered (t, s). Chain family: max chain-drag error 1.49 % → 0.14 %.", {
    x: 0.6, y: 5.35, w: 7.0, h: 0.3, fontSize: 10.5, italic: true, color: MUTED,
  });

  // Label + old-vs-new data card
  const cx = 7.9, cw = 4.83;
  card(s, cx, 3.2, cw, 3.0);
  text(s, "Label: the full residual block", { x: cx + 0.22, y: 3.35, w: cw - 0.44, h: 0.3, fontSize: 14, bold: true, color: TEAL });
  fit(s, "eq_label.png", cx + 0.22, 3.75, cw - 0.44, 0.5, "left", "middle");
  text(s, "All 36 entries; one unordered row per pair, since the models are reciprocal by construction.", {
    x: cx + 0.22, y: 4.35, w: cw - 0.44, h: 0.55, fontSize: 12,
  });
  text(s, "Same b1 model, old data → new data", { x: cx + 0.22, y: 5.05, w: cw - 0.44, h: 0.3, fontSize: 14, bold: true, color: TEAL });
  text(s, [
    { text: "8.97 / 22.1 %  →  6.87 / 19.8 %", options: { bold: true, breakLine: true } },
    { text: "translational / rotational validation error. Moments v2 on the same data: 3.98 / 15.4 %." },
  ], { x: cx + 0.22, y: 5.4, w: cw - 0.44, h: 1.2, fontSize: 12 });

  s.addNotes(
    "Generator: src/create_dataset_multibody_v2.py, BatchedMFS torch64 backend (fp64 pseudo-inverse, convergence judged on velocities), SLURM array 16539317, 4 x H200, 55-77 min per task, zero solver failures. " +
    "Each configuration stores the full grand mobility matrix, so any pair label (and the diagonal labels) can be derived later.\n" +
    "Family counts are ordered pairs within 8 (within 6: uniform 6.43 M, grown 5.13 M, lattice 1.15 M). Chain: 22,528 configurations generated, 6,400 used (96 k unordered pairs within 8).\n" +
    "Training cache for the shipped models: data/multibody_v2_cache_pc8c, 9.98 M unordered pairs, 62,448 configurations, 5.7 GB; configuration-level split (seed % 10 == 0).\n" +
    "Old dataset: 49,400 rows (29,400 + 20,000), K ~ U{1..10} neighbours sampled around the target, force/torque on the source only, labels from MFS 'fine'. Bands 7-8 held about 0.5 neighbours per row, so r_c = 8 was extrapolation.\n" +
    "Label convention: X2b uses +s_vec = source - target. The saved notebook used -s_vec, which flipped the RT/TR blocks - that is the origin of the published 38 % / 199 % '2-body only' numbers."
  );
}

// ---------- 5. Moments v3 ----------
{
  const s = pres.addSlide();
  header(s, "N-BODY", "Moments v3: band moments in, a reciprocal 6×6 block out", 5);
  const steps = [
    ["Neighbourhood", "all particles within 8 of the pair midpoint (about 24; no K cap)"],
    ["Band moments", "8 overlapping unit tent bands; count, dipole, quadrupole per band"],
    ["Invariants", "72 rotation-invariant, swap-even scalars + 4 distance features"],
    ["MLP", "76 → 128 → 64 → 128 → 64 → 93, about 41 k parameters"],
    ["Analytic bases", "93 coefficients → 6×6 block, reciprocal and O(3)-equivariant by construction"],
  ];
  const bw = 2.2, bg = 0.28, by = 1.5, bh = 1.75;
  steps.forEach(([t, d], i) => {
    const x = 0.6 + i * (bw + bg);
    card(s, x, by, bw, bh, i === 4 ? "E3F1F2" : CARD);
    text(s, `${i + 1}`, { x: x + 0.18, y: by + 0.14, w: 0.4, h: 0.4, fontSize: 20, bold: true, color: TEAL, fontFace: HEAD });
    text(s, t, { x: x + 0.18, y: by + 0.55, w: bw - 0.36, h: 0.3, fontSize: 14, bold: true });
    text(s, d, { x: x + 0.18, y: by + 0.9, w: bw - 0.36, h: 0.8, fontSize: 11.5 });
    if (i < 4) {
      s.addShape(pres.shapes.LINE, {
        x: x + bw + 0.03, y: by + bh / 2, w: bg - 0.06, h: 0,
        line: { color: TEAL, width: 2, endArrowType: "triangle" },
      });
    }
  });

  // Validation chart v2 vs v3
  s.addChart(pres.charts.BAR, [
    { name: "moments v2", labels: ["translational", "rotational", "TR block", "RT block"], values: [3.87, 15.53, 16.65, 15.91] },
    { name: "moments v3", labels: ["translational", "rotational", "TR block", "RT block"], values: [3.15, 8.29, 8.36, 8.04] },
  ], {
    x: 0.6, y: 3.55, w: 6.9, h: 3.35, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [RPYC, TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11,
    dataLabelColor: INK, dataLabelFormatCode: "0.0", showLegend: true, legendPos: "t", legendFontSize: 11,
    showTitle: true, title: "Validation error (%), ≈1 M held-out pairs", titleFontSize: 13, titleColor: INK, titleFontFace: BODY,
    catAxisLabelColor: INK, catAxisLabelFontSize: 11, valAxisLabelColor: MUTED, valAxisLabelFontSize: 10,
    valAxisMaxVal: 20, valGridLine: { color: "E3E8EE", size: 0.5 }, catGridLine: { style: "none" },
  });

  // Insight card
  const cx = 7.8, cw = 4.93;
  card(s, cx, 3.55, cw, 3.35);
  text(s, "Why the rotational error halved", { x: cx + 0.22, y: 3.7, w: cw - 0.44, h: 0.3, fontSize: 14, bold: true, color: TEAL });
  text(s, [
    { text: "v2 wrote the same tensor in both TR and RT corners. The labels' corners differ by 80 %, so the best tied fit keeps a 40 % corner residual; v2 sat at 43–45 %.", options: { bullet: true, breakLine: true } },
    { text: "v3 adds antisymmetric-under-swap ('class 2') bases and drops 24 quadratic ones: same 93 coefficients.", options: { bullet: true, breakLine: true } },
    { text: "Translation-translation block unchanged (2.9 %); the gain is all in the TR/RT corners.", options: { bullet: true, breakLine: true } },
    { text: "GPU port done: parity 1e-6, 1 M pair stage +1 %.", options: { bullet: true } },
  ], { x: cx + 0.22, y: 4.1, w: cw - 0.44, h: 2.7, fontSize: 12, paraSpaceAfter: 6 });

  s.addNotes(
    "Band moments per band a: s_a = sum w_a(r_k), v_a = sum w_a(r_k) r_hat_k, Q_a = sum w_a(r_k)(r_hat_k r_hat_k^T - I/3), about the pair midpoint. " +
    "The tents overlap so features (and velocities) stay continuous as a neighbour crosses a band edge.\n" +
    "Validation (pc8c held-out, about 1 M pairs, random unit force + torque): v2 lin/ang 3.87/15.53, block 4.60, TT 2.89, TR 16.65, RT 15.91, RR 10.40; " +
    "v3 3.15/8.29, block 3.40, TT 2.90, TR 8.36, RT 8.04, RR 10.46.\n" +
    "Published model: data/models/nbody_moments_v3_nb8lin_tr2_kinf_rc8_pc8c.pt (+ .json sidecar: K = None, r_c = 8, pair_cutoff = 8).\n" +
    "Evaluated and not adopted: truncated or coarser bands (cost 0.4-0.6 Fig-3 points), learned Bessel radial bands (+0.27/0.48 points - judged not worth a new mechanism), 64-wide MLP, reduced invariants.\n" +
    "Harness gains v2 -> v3 (both + diagonal): Fig 3 phi = 0.2 N = 200 7.51 -> 7.01 % (ang 6.30 -> 4.69); Fig 4 phi = 0.2 mean 5.77 -> 5.17; gravity phi = 0.2 3.19 -> 2.82, settling bias 1.11 -> 0.79."
  );
}

// ---------- 6. Fig 2 ----------
{
  const s = pres.addSlide();
  header(s, "RESULTS", "Fig 2: the n-body correction stack, published vs now", 6);
  pill(s, "PUBLISHED", 0.6, 1.45, OLD, 1.3);
  fit(s, "old_fig2.png", 0.6, 1.9, 5.2, 3.3, "left", "top");
  pill(s, "NOW", 6.2, 1.45, TEAL, 0.75);
  fit(s, "fig2_nbody_acc_bars.png", 6.2, 1.9, 6.53, 2.2, "left", "top");
  const sw = 2.04, sg = 0.2, sy = 4.35, sh = 1.45;
  stat(s, 6.2, sy, sw, sh, "12.8 → 3.2%", "translational: 2-body only → full stack", TEAL, CARD, 20);
  stat(s, 6.2 + sw + sg, sy, sw, sh, "10.0 → 2.5%", "rotational: 2-body only → full stack", TEAL, CARD, 20);
  stat(s, 6.2 + 2 * (sw + sg), sy, sw, sh, "≈ 4×", "lower error; every added term helps", TEAL, CARD, 20);
  card(s, 0.6, 5.45, 5.2, 1.15, CARD_OLD);
  text(s, [
    { text: "Caveat on the published panel. ", options: { bold: true, color: OLD } },
    { text: "Its 38 % / 199 % '2-body only' bars came from a sign-flipped label; the true values on those rows were 6.8 / 16.4 %." },
  ], { x: 0.82, y: 5.58, w: 4.76, h: 0.95, fontSize: 12 });
  footnote(s, "New panel: 384 validation configurations (uniform, grown, lattice), random unit force and torque; not the same rows as the published panel.", 6.75);
  s.addNotes(
    "New Fig 2 (figs/fig2_nbody_acc_bars.pdf, now included in the paper): translational / rotational PRMSE, 2-body 12.8/10.0 -> + n-body l=1 (b1) 6.1/5.3 -> + moments v3 (l=2) 3.6/3.3 -> + learned diagonal 3.2/2.5.\n" +
    "Published Fig 2 had two panels: the correction effect (38 % / 199 % -> 3.8 % / 11.1 %) and error vs K (2.43 % at K = 1 rising to 5.22 % at K = 10). The K panel is dropped.\n" +
    "The 38/199 % baseline was an artefact: the notebook built the 2-body term with -s_vec, which flips the RT/TR blocks; the true 2-body-only error on those rows was 6.8 / 16.4 %.\n" +
    "Chain family (evaluated, not plotted): lin 2.42 -> 1.22, ang 0.67 -> 0.15.\n" +
    "Different validation sets, so published vs new is not like-for-like; the like-for-like comparison is the new stack itself."
  );
}

// ---------- 7. Fig 3 ----------
{
  const s = pres.addSlide();
  header(s, "RESULTS", "Fig 3: accuracy vs volume fraction (N = 200), published vs now", 7);
  pill(s, "PUBLISHED", 0.6, 1.45, OLD, 1.3);
  fit(s, "old_fig3.png", 0.6, 1.9, 5.95, 3.35, "left", "top");
  pill(s, "NOW", 6.78, 1.45, TEAL, 0.75);
  fit(s, "fig3_phi_acc.png", 6.78, 1.9, 5.95, 3.35, "left", "top");
  const sw = 2.86, sg = 0.23, sy = 5.4, sh = 1.2;
  stat(s, 0.6, sy, sw, sh, "16.1 → 7.0 %", "n-body error at φ = 0.2", TEAL, CARD, 22);
  stat(s, 0.6 + (sw + sg), sy, sw, sh, "7.5 → 4.6 %", "n-body error at φ = 0.1", TEAL, CARD, 22);
  stat(s, 0.6 + 2 * (sw + sg), sy, sw, sh, "11.3 → 4.7 %", "rotational error at φ = 0.2", TEAL, CARD, 22);
  stat(s, 0.6 + 3 * (sw + sg), sy, sw, sh, "every φ", "n-body now beats 3-body summation (was crossed)", TEAL, CARD, 22);
  footnote(s, "Early look: 12 of 80 cells are still scored against legacy gap-0.05 truths (BLOCKING in update_plan.md).", 6.75);
  s.addNotes(
    "Published (grand_M_acc_uniform_fixed_N_P200) vs new (fig3_phi_acc), N = 200, relative RMSE %, mean of 10 seeds:\n" +
    "RPY 4.13 / 12.77 / 24.63 -> 4.13 / 13.39 / 22.80 (phi = 0.025 / 0.1 / 0.2)\n" +
    "NeMO 2-body 2.58 / 10.16 / 21.10 -> 2.55 / 10.64 / 19.54 (2-body now to r = 8)\n" +
    "3-body summation 2.25 / 7.54 / 13.77 -> 2.23 / 8.08 / 13.29\n" +
    "n-body 2.13 / 7.48 / 16.13 (b1) -> 1.51 / 4.56 / 7.01 (v3 + diagonal). Full new row: 1.51, 2.60, 3.74, 4.56, 5.44, 6.36, 7.25, 7.01.\n" +
    "Same truths, published b1 operator: 2.12 ... 15.01, so v3 + diag is 1.4x better at phi = 0.025, 1.7x at 0.1, 2.1x at 0.2. Worst particle at phi = 0.2: 40.1 -> 22.0 %.\n" +
    "BLOCKING: 12 truths (phi 0.05-0.2, seeds 123-125) come from the 2025-12 generator (min gap 0.05, uncentred box) and inflate those points; regenerate, re-score, re-render (recipe in update_plan.md).\n" +
    "Error growth with N is the uncorrected RPY far field beyond 8 radii, not the n-body model (fig3_n300_investigation.md)."
  );
}

// ---------- 8. SD and HIGNN ----------
{
  const s = pres.addSlide();
  header(s, "RESULTS", "Against Stokesian Dynamics and HIGNN (gravity, N = 200)", 8);
  const cats = ["φ = 2.5 %", "φ = 5 %", "φ = 10 %", "φ = 15 %"];
  s.addChart(pres.charts.LINE, [
    { name: "NeMO v3", labels: cats, values: [0.66, 1.09, 1.79, 2.41] },
    { name: "HIGNN (full)", labels: cats, values: [1.01, 1.93, 3.74, 5.47] },
    { name: "RPY", labels: cats, values: [1.13, 2.07, 4.02, 5.97] },
    { name: "SD far field only", labels: cats, values: [0.08, 0.13, 0.27, 0.50] },
  ], {
    x: 0.6, y: 1.4, w: 7.0, h: 5.35, chartColors: [TEAL, HIGNN, RPYC, SDFF], lineSize: 2.5,
    lineDataSymbol: "circle", lineDataSymbolSize: 8, showLegend: true, legendPos: "b", legendFontSize: 12,
    showTitle: true, title: "Translational PRMSE (%), torque-free spheres settling under gravity", titleFontSize: 13,
    titleColor: INK, titleFontFace: BODY, showValue: false, catAxisLabelColor: INK, catAxisLabelFontSize: 12, valAxisLabelColor: MUTED,
    valAxisLabelFontSize: 11, valAxisMinVal: 0, valAxisMaxVal: 7, valAxisMajorUnit: 1,
    valGridLine: { color: "E3E8EE", size: 0.5 }, catGridLine: { style: "none" },
  });
  // SD card
  const cx = 7.9, cw = 4.83;
  card(s, cx, 1.4, cw, 3.2, CARD_OLD);
  text(s, "Stokesian Dynamics, as shipped", { x: cx + 0.22, y: 1.53, w: cw - 0.44, h: 0.3, fontSize: 14, bold: true, color: OLD });
  text(s, [{ text: "4.9" }, { text: " → ", options: { fontFace: BODY } }, { text: "18.9 %" }], { x: cx + 0.22, y: 1.85, w: cw - 0.44, h: 0.5, fontSize: 26, bold: true, color: OLD, fontFace: HEAD, valign: "middle" });
  text(s, "at φ = 5 → 15 %: 3.3–8.1× worse than NeMO (off this chart)", { x: cx + 0.22, y: 2.36, w: cw - 0.44, h: 0.3, fontSize: 12, color: INK });
  text(s, [
    { text: "Lubrication is pairwise additive, R(2B, exact) − R(2B, ∞): exact for two spheres, but it over-resists the collective settling of a cloud (Ichiki, JFM 2002).", options: { bullet: true, breakLine: true } },
    { text: "Error grows with the number of corrected pairs (0.26 → 12.7 % at φ = 0.1); mean settling speed 17.6 vs the true 20.0.", options: { bullet: true, breakLine: true } },
    { text: "SD's far field alone is the most accurate, but it is an O(N³) dense solve.", options: { bullet: true } },
  ], { x: cx + 0.22, y: 2.75, w: cw - 0.44, h: 1.95, fontSize: 11.5, paraSpaceAfter: 4 });
  // HIGNN card
  card(s, cx, 4.8, cw, 1.8);
  text(s, "HIGNN (3-body terms, cutoff 5)", { x: cx + 0.22, y: 4.93, w: cw - 0.44, h: 0.3, fontSize: 14, bold: true, color: HIGNN });
  text(s, [
    { text: "1.5–2.3× less accurate than NeMO at N = 200.", options: { bullet: true, breakLine: true } },
    { text: "Gap closes to ≈ 1.06× at N = 10,000: shared pairwise far-field bias.", options: { bullet: true, breakLine: true } },
    { text: "Translational only: no torques, no rotations.", options: { bullet: true } },
  ], { x: cx + 0.22, y: 5.28, w: cw - 0.44, h: 1.25, fontSize: 11.5, paraSpaceAfter: 3 });
  s.addNotes(
    "Protocol: exp fig4g in data/paper_accuracy_v2.csv (gravity, torque-free, N = 200, 10 configurations per point). NeMO = M_mom_v3_nb8lin_tr2_pc8c_diag. " +
    "The existing figures (figures/fig_sd_compare_*.png, fig_hignn_compare_*.png) were rendered with the v2 model on 2026-09-13 and should be re-rendered with v3.\n" +
    "All 8 phi, translational PRMSE %: NeMO v3 0.66, 1.09, 1.54, 1.79, 2.17, 2.41, 2.58, 2.82; SD 2.16, 4.88, 8.81, 11.87, 15.25, 18.91, 22.13, 25.18; " +
    "SD far field 0.08 ... 0.77; RPY 1.13 ... 7.74. HIGNN only at 0.025/0.05/0.1/0.15: full 1.01/1.93/3.74/5.47, engine (2-body) 1.23/2.20/4.22/6.24 (about RPY + 5 %).\n" +
    "SD = Townsend's code (FTS far field + pairwise lubrication, non-periodic, one static mobility solve, 11N dense inverse, 2-4 s at N = 200). " +
    "Diagnostic (benchmarks/sd_diagnostics.py): SD matches MFS to 1e-7 for two spheres; at N = 200, phi = 0.1, error rises 0.26 -> 5.0 -> 8.2 -> 11.8 -> 12.7 % as the lubrication cutoff admits 0 -> 5.8 corrected pairs per sphere.\n" +
    "Random wrench (force + torque) at phi = 0.1: SD far field 2.76, NeMO v3 4.12, SD 8.73, RPY about 12 %. SD's rotations are the best there (1.30 vs 2.30 %) - its lubrication helps rotations.\n" +
    "HIGNN (Pan group, H-HIGNN): learned 2-body kernel over all pairs + 3-body and self corrections within R_cut = 5; fp32; translational only. Gap to NeMO at N = 10,000, phi = 0.1: 3.42 vs 3.22 %."
  );
}

// ---------- 9. Fig 7 ----------
{
  const s = pres.addSlide();
  header(s, "VALIDATION", "Fig 7: three spheres on a triangle (Wilson 2013), published vs now", 9);
  pill(s, "PUBLISHED · b1", 0.6, 1.4, OLD, 1.6);
  fit(s, "old_fig7.png", 0.6, 1.8, 5.95, 4.05, "center", "top");
  pill(s, "NOW · moments v2 and v3", 6.78, 1.4, TEAL, 2.45);
  fit(s, "fig7_helen_3body.png", 6.78, 1.8, 5.95, 4.05, "center", "top");
  const sw = 3.88, sg = 0.25, sy = 5.97, sh = 1.05;
  stat(s, 0.6, sy, sw, sh, "+55 % → −2 %", "rotation error Ω at S = 2.1 (v2 was +36 %)", TEAL, CARD, 22);
  stat(s, 0.6 + sw + sg, sy, sw, sh, "0.0086 → 0.0012", "mean |deviation| from Wilson, S ≥ 2.1; SD: 0.0035", TEAL, CARD, 22);
  stat(s, 0.6 + 2 * (sw + sg), sy, sw, sh, "0.117 → 0.020", "U3 at near-contact S = 2.01 (Wilson: 0.005)", TEAL, CARD, 22);
  s.addNotes(
    "Figure file name is unchanged (figs/helens_3body_comparison_nbody.pdf); the old one is in ~/nemo git HEAD, the new one is pinn-stokes figures/fig7_helen_3body.pdf.\n" +
    "Omega error vs MFS (%), S = 2.01 / 2.1 / 2.5 / 3 / 4 / 6: published b1 +113 / +55 / +26 / +16 / +6 / +1; v2 + diag +78 / +36 / +14 / +8 / +3 / +0.5; " +
    "v3 + diag +22 / -2 / -1 / +1 / -2 / -2; SD -18 / -1.3 / 0 / -0.5 / -0.2 / -0.1.\n" +
    "The v2 -> v3 jump in Omega is the split TR/RT corners (slide 5). U3 at S = 2.1: +7.5 % (v2) -> +3.6 % (v3).\n" +
    "Paper prose after the figure (lines 249-251) still calls U3 and Omega 'the weak spots' - stale."
  );
}

// ---------- 10. Ring (Fig 9 candidate) ----------
{
  const s = pres.addSlide();
  header(s, "VALIDATION", "Fig 9 candidate: a ring of 5 spheres sedimenting in its plane", 10);
  const im = fit(s, "fig_ring_sed_P5_S0.5.png", 7.55, 1.3, 5.18, 5.95, "right", "top");
  text(s, "Jordan & Lockerby (JCP 2025) ring, gap S = 0.5 R, equal force in the ring plane. Truth: MFS at every RK4 stage; runs stop at gap 0.1 R.", {
    x: 0.6, y: 1.4, w: 6.6, h: 0.62, fontSize: 13,
  });
  text(s, "Distance fallen before the ring pinches to gap 0.1 R", { x: 0.6, y: 2.2, w: 6.6, h: 0.3, fontSize: 13, bold: true, color: TEAL });
  const sw = 3.2, sg = 0.2, sh = 1.12;
  stat(s, 0.6, 2.6, sw, sh, "17.7 R", "truth (MFS)", INK, CARD, 24);
  stat(s, 0.6 + sw + sg, 2.6, sw, sh, "17.0 R", "NeMO: within 4 %", TEAL, "E3F1F2", 24);
  stat(s, 0.6, 2.6 + sh + sg, sw, sh, "9.5 R", "RPY: pinches 46 % too early", OLD, CARD_OLD, 24);
  stat(s, 0.6 + sw + sg, 2.6 + sh + sg, sw, sh, "8.5 R", "2-body NN only: 52 % too early", OLD, CARD_OLD, 24);
  card(s, 0.6, 5.2, 6.6, 1.2);
  text(s, [
    { text: "Static coefficients at P = 5: ", options: { bold: true } },
    { text: "ring-deformation error 54 % (RPY) → 2.5 % (NeMO); in-plane mobility 3.9 → 0.1 %. ", options: { breakLine: true } },
    { text: "The pair NN alone is no better than RPY: the many-body terms fix the deformation. Instantaneous and exact, unlike the chaotic 3-sphere test." },
  ], { x: 0.82, y: 5.32, w: 6.16, h: 1.0, fontSize: 12 });
  pill(s, "NEMO HERE = MOMENTS V2 + DIAG (RUN BEFORE V3)", 0.6, 6.62, MUTED, 4.3);
  s.addNotes(
    "Setup (figures/fig_ring_sedimentation.py): regular pentagon of unit spheres, surface gap S = 0.5 R, force (0, -1, 0) on every sphere (in the ring plane), RK4 dt = 1, " +
    "truth = BatchedMFS fine/triton32 at every stage (0.1 s per solve; matches Jordan & Lockerby Table B.10 to 5 digits at t = 0). For P < 7 the neighbours squeeze the trailing sphere, so the ring pinches.\n" +
    "Pinch distance (gap 0.1 R), P = 4 / 5 / 6: truth 12.8 / 17.7 / 24.9 R; NeMO 12.1 / 17.0 / 21.6; RPY 6.4 / 9.5 / 16.7; 2-body only 6.8 / 8.5 / 12.5. " +
    "Shape error vs truth at t = 70: NeMO 0.016 R, RPY 0.113, 2-body 0.127. Rotation runs about 10 % fast (NeMO) vs 20 % (RPY).\n" +
    "Static, P = 5, S = 0.5 vs exact tables: M_par 3.85 % (RPY) / 0.10 % (NeMO); deformation coefficient M_circ 54 % / 2.5 %; in-plane rotation N_zt 27 % / 15 %. " +
    "Mean over the 40 near-field cells (S <= 2 R, P = 3-10): M_par 3.36 -> 0.28 %, M_circ 57 -> 18 % of scale, N_zt 39 -> 19 %.\n" +
    "Weak spots: NeMO's perpendicular rotation N_tz is worse than RPY for S >= 0.5 (6.1 vs 3.1 % at S = 0.5); for P >= 7 at S = 1-2 R the deformation coefficient is under-predicted (P = 7 zero crossing: exact 1.58 R, RPY 1.20, NeMO 2.33).\n" +
    "Why replace the current Fig 9 (3 falling spheres): that test is chaotic; the moments re-run was worse than the published b1 panel (mean deviation 3.27 vs 1.44 radii) because the corrections' ~1e-3 noise floor exceeds the true many-body residual on that dilute geometry.\n" +
    "This run used moments v2 + diag (2026-09-07). A v3 re-run is cheap (truth trajectories are cached)."
  );
}

// ---------- 11. Performance ----------
{
  const s = pres.addSlide();
  header(s, "PERFORMANCE", "Two drops, 1 M particles: H200 timing vs H-HIGNN", 11);
  const cats = ["H-HIGNN · 4× RTX A4500", "NeMO (paper, b1) · 1× A4500", "NeMO v3 · 1× H200"];
  s.addChart(pres.charts.BAR, [
    { name: "H-HIGNN", labels: cats, values: [28.8, 0, 0] },
    { name: "NeMO (b1)", labels: cats, values: [0, 1.12, 0] },
    { name: "NeMO v3", labels: cats, values: [0, 0, 0.44] },
  ], {
    x: 0.6, y: 1.4, w: 6.5, h: 3.35, barDir: "bar", barGrouping: "clustered", barOverlapPct: 100, barGapWidthPct: 50,
    chartColors: [HIGNN, RPYC, TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12,
    dataLabelColor: INK, dataLabelFormatCode: '0.0#" s";;;', showLegend: false, valAxisHidden: true,
    showTitle: true, title: "Wall time per time step (s)", titleFontSize: 13, titleColor: INK, titleFontFace: BODY,
    catAxisLabelColor: INK, catAxisLabelFontSize: 11, catAxisOrientation: "maxMin", valAxisLabelColor: MUTED,
    valAxisLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 35, valGridLine: { style: "none" },
    catGridLine: { style: "none" },
  });
  s.addChart(pres.charts.BAR, [
    { name: "ms per step", labels: ["far field", "2-body + self", "neighbours", "moments pairs", "diagonal"], values: [70, 7, 4, 295, 63] },
  ], {
    x: 7.35, y: 1.4, w: 5.38, h: 3.35, barDir: "col", chartColors: [TEAL], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFontSize: 12, dataLabelColor: INK, dataLabelFormatCode: "0", showLegend: false,
    showTitle: true, title: "NeMO v3 on H200: stage time (ms), 0.44 s step", titleFontSize: 13, titleColor: INK, titleFontFace: BODY,
    catAxisLabelColor: INK, catAxisLabelFontSize: 11, valAxisLabelColor: MUTED, valAxisLabelFontSize: 10,
    valAxisMinVal: 0, valAxisMaxVal: 350, valGridLine: { color: "E3E8EE", size: 0.5 }, catGridLine: { style: "none" },
  });
  const sw = 2.86, sg = 0.23, sy = 5.0, sh = 1.3;
  stat(s, 0.6, sy, sw, sh, "66.6 s", "150 steps of the 1 M two-drop run on one H200");
  stat(s, 0.6 + (sw + sg), sy, sw, sh, "≈ 65×", "faster than H-HIGNN's 28.8 s/step (different hardware)");
  stat(s, 0.6 + 2 * (sw + sg), sy, sw, sh, "25.8×", "same GPU model, ¼ of the GPUs (old b1 operator)");
  stat(s, 0.6 + 3 * (sw + sg), sy, sw, sh, "39.3 M", "largest system on one H200 (int32 pair count, not memory)");
  footnote(s, "The paper's current H200 figure (b1) is 0.280 s/step: v3 is 1.6× slower but 1.7–2.1× more accurate (Fig 3, φ = 0.1–0.2). HIGNN computes no rotations; fidelity is not matched.", 6.5);
  s.addNotes(
    "Two drops, N = 1,047,968, current v3 NeMO (moments pairs + diagonal, fp16 MLP, switch 8), widebvh fp32 level-2 far field, single H200 (job 17620387). " +
    "50-step means: far field 70.0 ms, self + 2-body (distance LUT) 7.25, neighbour search 4.1, moments pair correction 295 (24.8 M pairs), learned diagonal 62.7; step 0.44 s. " +
    "150 steps 66.6 s (mean 443.7 ms). Torch peak 2.0-2.2 GB (plus widebvh's own cudaMalloc).\n" +
    "Timing variant pc6 (moments correction only on d <= 6, same weights; accuracy NOT measured): 0.267 s/step, 150 steps 40.4 s - about 108x vs H-HIGNN.\n" +
    "Earlier numbers: original paper (warp far field, b1 switch 6) 0.48 s/step; current paper text (b1, widebvh fp64) 0.280 s/step, 150 steps 42.1 s; RTX A4500 (old operator, fp32 level 3) 1.12 s/step. " +
    "Single 1 M apply (Fig 12 protocol): 558.8 ms vs 252 ms baseline (2.2x), because switch 8 means 2.4x more pairs plus the moments network.\n" +
    "Capacity: 340^3 = 39.3 M particles (24.4 s apply, 55.7 of 140 GB); limit is the int32 near-pair count in src/hashgrid_neighbors.py - fix is int64 counts/offsets. Old switch-6 operator reached 65.45 M.\n" +
    "H-HIGNN (Ma, Ye, Safdarian & Pan, arXiv 2505.08174, JCP): N = 1,046,610 two drops, 28.8 s per step on 4 x RTX A4500 (50 steps in 24 min), H-matrix zeta = 0.1, C_leaf = 50, fp32, translational only, many-body terms within R_cut = 5. " +
    "Fairness caveats: different hardware; NeMO also computes rotations, torque coupling and the RPY far field; fidelity is not controlled either way. v3 has not yet been timed on an A4500."
  );
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote " + f));
