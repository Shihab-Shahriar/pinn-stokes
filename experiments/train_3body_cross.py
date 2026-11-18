#!/usr/bin/env python3
"""Train the 3-body ("triplet summation", HIGNN-style) cross correction used by `src/mob_op_3body.py` (NNMob3B),
on residuals relative to a frozen two-body net. Script version of `experiments/3body-latest.ipynb`: same data,
features, architecture and recipe, with the notebook's bugs fixed (listed below).

Data: `data/3b_cross/{X,Y}_sphere_*.npy` (src/create_dataset_3b_cross_sphere_only.py; copied from the old checkout
~/repo/data/3b_cross, gitignored). 5 files x 4000 rows. Each row: target t at the origin, source s and passive sphere k
at |x| in [2.04, 8] (linearly decaying density, surface gaps > 0.02), random force and torque of magnitude 6*pi on s
only. Y = the target's 6-velocity from a three-sphere MFS solve at "fine" resolution (234 boundary nodes / sphere,
GS tol 1e-7; reproduced by BatchedMFS fine to 3e-8).

Labels: Y - v2b with v2b the frozen two-body net's prediction evaluated exactly as the operators do it
(`nbody_features.two_body_velocity`: X2b = [+s_vec = source - target, d, (d-5.01)^2, (..)^4, d-2], the operator's
constant 5.01). The triplet net predicts 10 coefficients on the triplet tensor basis (TT: I, ee, ff, sym(ef); RT = TR:
[e]x, [f]x; RR: as TT), e = (t - s)/|t - s|, f = (t - k)/|t - k| -- as NNMob3B builds them.

Bugs fixed relative to the notebook:
  1. Each (X, Y) file pair was loaded twice (the loop runs over every file in the directory, X* and Y*): 40,000 rows of
     which 20,000 unique, so 79 % of the "validation" rows had an exact copy in the training set.
  2. The two-body term of the residual labels used -s_vec (target - source) as the 2b net's input. L3 is odd in the
     axis, so the RT/TR blocks of v2b were flipped and the labels absorbed a spurious 2 x (RT/TR part of v2b), 18x / 37x
     the true residual (lin / ang). NNMob3B adds the 2b term with +s_vec, which is why it zeroed the triplet TR block
     and angular output.
  3. The 2b feature constant was 5.0083 (the published net's training notebook), not the operator's 5.01.

Recipe: the notebook's (Adam 1e-3, cosine, MSE, batch 256, seed 411), except epochs 350 -> 700. Removing the duplicates
halves the batches per epoch (125 -> 62), so 700 epochs is the notebook's optimizer-step count (43,750 -> 43,400) and
per-row exposure; at 350 the model is under-trained (validation lin 1.67-1.98 %, ang 5.8-7.4 % over seeds 411-413, i.e.
an angular correction worse than none) vs 1.37-1.48 % / 3.8-4.2 % at 700.

Split: 80/20 over the 20,000 unique rows. The validation set contains the 824 unique rows that the shipped
3body_cross.pt never saw in training (both copies fell in its validation split; reconstructed from the notebook's
seed and file order, and checked against a printed validation row), plus a random fill, so old and new models can be
scored on common unseen rows (`--compare`).

    python experiments/train_3body_cross.py                       # -> data/models/3body_cross_t32.{pt,json}
    python experiments/train_3body_cross.py --compare-only        # validation table of the published models

The default base is the current stack's 2b net (the exact-label MLP, data/models/two_body_mlp32_exact.pt; 2026-11-15).
3body_cross_2bx.pt was trained on the previous one: --two-body data/models/two_body_matrix_xfine.pt
--out data/models/3body_cross_2bx.pt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if p != str(ROOT)]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src import nbody_features as nf  # noqa: E402
from src.mob_op_3body import triplet_block, triplet_block_corrected  # noqa: E402

DATA_DIR = Path("data/3b_cross")
OLD_MODEL = "data/models/3body_cross.pt"
OLD_TWO_BODY = "data/models/two_body_combined_model.pt"
NEW_TWO_BODY = "data/models/two_body_mlp32_exact.pt"   # the current stack's 2b net (default base)
MEDIAN_2B = nf.MEDIAN_2B_OPERATOR            # 5.01, NNMob.get_two_vel's constant (and the Xfine net's training one)
# Feature-centring constants hard-coded in NNMob3B (= the dataset means; unchanged by the de-duplication)
MEAN_DIST_S, MEAN_DIST_K, MEAN_DIST_SK = 4.724224262198524, 4.701194833185605, 6.676046130020521
FEATURES = ['x_s', 'y_s', 'z_s', 'x_k', 'y_k', 'z_k', 'dist_s', 'dist_s_sq', 'dist_s_sqsq', 'min_dist_s',
            'dist_k', 'dist_k_sq', 'dist_k_sqsq', 'min_dist_k', 'dist_sk', 'dist_sk_sq', 'dist_sk_sqsq']
# os.listdir order of ~/repo/data/3b_cross when the notebook ran (needed only to rebuild the old split)
NOTEBOOK_LISTDIR = ['Y_sphere_23_04_894.npy', 'Y_sphere_23_04_566.npy', 'X_sphere_23_03_940.npy', 'X_sphere_23_04_603.npy',
                    'Y_sphere_23_04_603.npy', 'X_sphere_23_03_23.npy', 'X_sphere_23_04_894.npy', 'Y_sphere_23_03_23.npy',
                    'Y_sphere_23_03_940.npy', 'X_sphere_23_04_566.npy']


# ----------------------------------------------------------------------------- data
def load_unique(data_dir: Path = DATA_DIR):
    """Each (X, Y) pair once, sorted by tag."""
    tags = sorted(f[len("X_"):] for f in os.listdir(data_dir) if f.startswith("X_sphere_") and f.endswith(".npy"))
    assert tags, f"no X_sphere_*.npy in {data_dir}"
    X = np.concatenate([np.load(data_dir / f"X_{t}") for t in tags]).astype(np.float64)
    Y = np.concatenate([np.load(data_dir / f"Y_{t}") for t in tags]).astype(np.float64)
    assert X.shape[1] == 16 and Y.shape[1] == 6 and len(X) == len(Y)
    assert len(np.unique(np.hstack([X, Y]), axis=0)) == len(X), "duplicate rows"
    return X, Y


def features(X: np.ndarray) -> np.ndarray:
    """The notebook's 17 columns (target at origin, dvec = target - source / target - k), float64."""
    cs, ck = X[:, 0:3], X[:, 11:14]
    ds, dk = X[:, 3] - MEAN_DIST_S, X[:, 14] - MEAN_DIST_K
    dsk = np.linalg.norm(cs - ck, axis=1) - MEAN_DIST_SK
    return np.column_stack([-cs, -ck, ds, ds**2, ds**4, X[:, 4], dk, dk**2, dk**4, X[:, 15], dsk, dsk**2, dsk**4])


def check_dataset(X: np.ndarray) -> dict:
    cs, ck = X[:, 0:3], X[:, 11:14]
    assert np.allclose(np.linalg.norm(cs, axis=1), X[:, 3]) and np.allclose(np.linalg.norm(ck, axis=1), X[:, 14])
    assert np.allclose(X[:, 4], X[:, 3] - 2) and np.allclose(X[:, 15], X[:, 14] - 2)
    dsk = np.linalg.norm(cs - ck, axis=1)
    for got, want in ((X[:, 3].mean(), MEAN_DIST_S), (X[:, 14].mean(), MEAN_DIST_K), (dsk.mean(), MEAN_DIST_SK)):
        assert abs(got - want) < 1e-9, (got, want)  # NNMob3B's hard-coded centring constants
    return {"dist_s": [float(X[:, 3].min()), float(X[:, 3].max())], "dist_k": [float(X[:, 14].min()), float(X[:, 14].max())],
            "dist_sk": [float(dsk.min()), float(dsk.max())]}


def old_notebook_unseen(X: np.ndarray, Y: np.ndarray, data_dir: Path = DATA_DIR) -> np.ndarray:
    """Indices (into the unique arrays) of the rows the shipped 3body_cross.pt never trained on: rebuild the notebook's
    duplicated 40,000-row table in its file order, its torch.manual_seed(411) CUDA randperm and 80/20 split."""
    Xd = np.concatenate([np.load(data_dir / f"X{f[1:]}") for f in NOTEBOOK_LISTDIR])
    Yd = np.concatenate([np.load(data_dir / f"Y{f[1:]}") for f in NOTEBOOK_LISTDIR])
    torch.manual_seed(411)
    perm = torch.randperm(len(Xd), device="cuda").cpu().numpy()
    tr, va = perm[:int(0.8 * len(Xd))], perm[int(0.8 * len(Xd)):]
    # fingerprint: the notebook printed val_dist_tensor[185, [6, 10, 14]] and val_velocity_tensor[185]
    f185 = features(Xd[va[185:186]])[0, [6, 10, 14]]
    assert np.allclose(f185, [-1.258089, -2.584173, -1.851157], atol=2e-6), f185
    assert np.allclose(Yd[va[185], :3], [-0.109013, 0.234673, -0.274385], atol=2e-6), Yd[va[185]]
    key = {r.tobytes(): i for i, r in enumerate(np.hstack([X, Y]))}
    uid = np.array([key[r.tobytes()] for r in np.hstack([Xd, Yd])])
    seen = np.zeros(len(X), bool)
    seen[uid[tr]] = True
    return np.flatnonzero(~seen)


def make_split(n: int, must_val: np.ndarray, frac: float = 0.8, seed: int = 41):
    rng = np.random.default_rng(seed)
    rest = rng.permutation(np.setdiff1d(np.arange(n), must_val))
    n_val = n - int(frac * n)
    assert len(must_val) <= n_val
    val = np.sort(np.concatenate([must_val, rest[:n_val - len(must_val)]]))
    train = rng.permutation(rest[n_val - len(must_val):])
    assert len(np.intersect1d(train, val)) == 0 and len(train) + len(val) == n
    return train, val


def v2b(two_nn, X: np.ndarray) -> np.ndarray:
    """Two-body prediction of the target's velocity, operator convention (+s_vec = source - target; CPU fp32)."""
    return nf.two_body_velocity(two_nn, X[:, 0:3], X[:, 3], X[:, 5:11], median_2b=MEDIAN_2B, mu=1.0, device="cpu")


# ----------------------------------------------------------------------------- model
class ThreeBodyNet(nn.Module):
    """The notebook's net (17 - 6 = 11 inputs -> 10 coefficients). forward(X[:, 6:]) is what NNMob3B calls; the
    frozen 2b net and the constants ride along so the .pt says which base its labels are relative to."""

    def __init__(self, input_dim: int, two_nn, median_2b: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.SiLU(),
            nn.Linear(64, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 128), nn.SiLU(),
            nn.Linear(128, 10))
        self.two_nn = two_nn
        self.median_2b = median_2b
        self.mean_dist_s = MEAN_DIST_S
        self.mean_dist_k = MEAN_DIST_K
        self.mean_dist_sk = MEAN_DIST_SK

    def forward(self, X):
        return self.net(X)


def triplet_velocity(model, feat: torch.Tensor, force: torch.Tensor, tt_only: bool = False) -> torch.Tensor:
    coeff = model(feat[:, 6:])
    K = (triplet_block_corrected if tt_only else triplet_block)(feat[:, 0:3], feat[:, 3:6], coeff)
    v = torch.einsum('bij,bj->bi', K, force)
    if tt_only:  # NNMob3B(full_block=False): TR = 0 and the angular output zeroed
        v = torch.cat([v[:, :3], torch.zeros_like(v[:, 3:])], 1)
    return v


def train(feat_tr, F_tr, y_tr, two_nn, epochs=700, batch_size=256, lr=1e-3, seed=411, device="cuda", log=print):
    """The notebook recipe: Adam 1e-3, cosine over `epochs`, MSE on the residual velocity, batch 256 (last partial
    batch dropped), reshuffled every epoch, last-epoch weights."""
    torch.manual_seed(seed)
    np.random.seed(41)
    dev = torch.device(device)
    model = ThreeBodyNet(feat_tr.shape[1] - 6, two_nn, MEDIAN_2B).to(dev)
    opt = torch.optim.Adam(model.net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.MSELoss()
    Xt = torch.tensor(feat_tr, dtype=torch.float32, device=dev)
    Ft = torch.tensor(F_tr, dtype=torch.float32, device=dev)
    Yt = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    n_batches = len(Xt) // batch_size
    t0 = time.time()
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        Xt, Ft, Yt = Xt[perm], Ft[perm], Yt[perm]
        tot = 0.0
        for it in range(n_batches):
            sl = slice(it * batch_size, (it + 1) * batch_size)
            opt.zero_grad()
            loss = crit(triplet_velocity(model, Xt[sl], Ft[sl]), Yt[sl])
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        if epoch % 25 == 0 or epoch == epochs - 1:
            history.append((epoch, tot / n_batches))
            log(f"epoch {epoch:4d}  train MSE {tot / n_batches:.3e}  ({time.time() - t0:.0f} s)")
    return model.eval(), history


# ----------------------------------------------------------------------------- evaluation
def metrics(pred: np.ndarray, Y: np.ndarray) -> dict:
    e = pred - Y
    rmse = np.sqrt((e**2).mean(0))
    return {"rmse": float(np.sqrt((e**2).mean())),
            "rel_l2_lin_pct": float(100 * np.linalg.norm(e[:, :3]) / np.linalg.norm(Y[:, :3])),
            "rel_l2_ang_pct": float(100 * np.linalg.norm(e[:, 3:]) / np.linalg.norm(Y[:, 3:])),
            "rmse_over_mean_abs_pct": [round(float(x), 3) for x in 100 * rmse / np.abs(Y).mean(0)]}


def predict(model, X: np.ndarray, base: np.ndarray, tt_only: bool) -> np.ndarray:
    feat = torch.tensor(features(X), dtype=torch.float32)
    F = torch.tensor(X[:, 5:11], dtype=torch.float32)
    with torch.no_grad():
        return base + triplet_velocity(model, feat, F, tt_only).numpy().astype(np.float64)


def compare_table(X, Y, sets: dict, new_model=None, two_body: str = NEW_TWO_BODY) -> list[dict]:
    """Validation rows: (model, convention) x evaluation set; `two_body` is the new triplet net's base."""
    two_old = torch.jit.load(OLD_TWO_BODY, map_location="cpu").eval()
    two_new = torch.jit.load(two_body, map_location="cpu").eval()
    base = Path(two_body).stem
    old = torch.jit.load(OLD_MODEL, map_location="cpu").eval()
    b_old, b_new = v2b(two_old, X), v2b(two_new, X)
    b_old_nb = nf.two_body_velocity(two_old, -X[:, 0:3], X[:, 3], X[:, 5:11], median_2b=nf.MEDIAN_2B)  # notebook
    preds = {
        "published 2b only": b_old,
        f"{base} 2b only": b_new,
        "old 3b, notebook convention (-s_vec 2b, full block)": predict(old, X, b_old_nb, False),
        "old 3b, operator convention (+s_vec 2b, full block)": predict(old, X, b_old, False),
        "old 3b as M_3b_sw8 uses it (+s_vec 2b, TT only)": predict(old, X, b_old, True),
    }
    if new_model is not None:
        preds[f"new 3b on {base}, full block"] = predict(new_model, X, b_new, False)
        preds[f"new 3b on {base}, TT only (as M_3b_sw8_*)"] = predict(new_model, X, b_new, True)
    rows = []
    for set_name, idx in sets.items():
        for name, p in preds.items():
            rows.append({"set": set_name, "n": int(len(idx)), "model": name, **metrics(p[idx], Y[idx])})
    return rows


def print_table(rows):
    for r in rows:
        print(f"{r['set']:<28} {r['model']:<52} RMSE {r['rmse']:.6f}  lin {r['rel_l2_lin_pct']:6.2f} %  "
              f"ang {r['rel_l2_ang_pct']:6.2f} %   rmse/mean|Y| % {r['rmse_over_mean_abs_pct']}")


def md5(path) -> str:
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--two-body", default=NEW_TWO_BODY, help="frozen 2b net the labels are residuals over")
    ap.add_argument("--out", type=Path, default=Path("data/models/3body_cross_t32.pt"))
    ap.add_argument("--epochs", type=int, default=700, help="the notebook's 350 on its doubled rows (see docstring)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=411)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--compare-only", action="store_true", help="validation table of the published models, no training")
    args = ap.parse_args()
    assert args.out.resolve() != Path(OLD_MODEL).resolve(), "never overwrite the published 3body_cross.pt"

    X, Y = load_unique()
    ranges = check_dataset(X)
    unseen_old = old_notebook_unseen(X, Y)
    tr, va = make_split(len(X), unseen_old)
    print(f"[data] {len(X)} unique rows; ranges {ranges}; train {len(tr)}, val {len(va)} "
          f"(incl. the {len(unseen_old)} rows the shipped model never trained on)")
    sets = {"val (new split)": va, "val, unseen by old model": unseen_old}
    if args.compare_only:
        print_table(compare_table(X, Y, sets, two_body=args.two_body))
        return

    two_nn = torch.jit.load(args.two_body, map_location="cpu").eval()
    y_res = Y - v2b(two_nn, X)
    feat = features(X)
    two_dev = torch.jit.load(args.two_body, map_location=args.device).eval()
    model, history = train(feat[tr], X[tr, 5:11], y_res[tr], two_dev, epochs=args.epochs, batch_size=args.batch,
                           lr=args.lr, seed=args.seed, device=args.device)
    model = model.cpu()
    model.two_nn = torch.jit.load(args.two_body, map_location="cpu").eval()
    rows = compare_table(X, Y, sets, new_model=model, two_body=args.two_body)
    print_table(rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model).save(str(args.out))
    reloaded = torch.jit.load(str(args.out), map_location="cpu").eval()
    with torch.no_grad():
        f = torch.tensor(feat[va[:256], 6:], dtype=torch.float32)
        assert torch.allclose(reloaded(f), model(f), atol=0, rtol=0)
    side = {
        "model": str(args.out), "source": "experiments/train_3body_cross.py", "data": str(DATA_DIR),
        "n_unique_rows": int(len(X)), "n_train": int(len(tr)), "n_val": int(len(va)),
        "split": "80/20 over unique rows; val includes the rows the shipped 3body_cross.pt never trained on; rng seed 41",
        "two_body": args.two_body, "two_body_md5": md5(args.two_body), "median_2b": MEDIAN_2B,
        "labels": "Y_MFS(three spheres, fine) - two_body_velocity(+s_vec = source - target, median 5.01); force on s only",
        "truth_resolution": "fine (234 boundary nodes / sphere), GS tol 1e-7",
        "ranges": ranges, "triplet_cutoff_covered": min(ranges["dist_s"][1], ranges["dist_k"][1]),
        "features": FEATURES, "mean_dist": [MEAN_DIST_S, MEAN_DIST_K, MEAN_DIST_SK],
        "block": "TT: I, ee, ff, sym(e,f); RT = TR: [e]x, [f]x; RR: I, ee, ff, sym(e,f); e = (t-s)/|t-s|, f = (t-k)/|t-k|",
        "recipe": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "optimizer": "Adam",
                   "schedule": "CosineAnnealingLR(T_max=epochs)", "loss": "MSE on residual velocity", "seed": args.seed,
                   "device": args.device},
        "train_history": history, "validation": rows,
    }
    args.out.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(f"-> {args.out} (+ .json)")


if __name__ == "__main__":
    main()
