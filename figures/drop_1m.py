#!/usr/bin/env python3
"""Figure 14 (paper: figs/img_drop_1m.pdf): the 1M-particle two-drop sedimentation of
H-HIGNN, six snapshots rendered as lit spheres and coloured by speed.

Every particle is drawn as a sphere of its true radius (a = 1) by a small z-buffer
splatter in torch (GPU if one is free, else CPU), shaded with a key and fill light,
screen-space ambient occlusion and depth darkening, and supersampled. Diffuse light
mixes each sphere's normal with the cloud's surface normal (from the smoothed depth
buffer), weighted low (MACRO) so the particle texture dominates and the clouds do not
read as carved solids. The front half of each cloud (y < 0) is cut away, so the cut face
shows the interior: the trailing drop's column driving through the leading drop, which
wraps around it. The thin particle-free layer between them is the clear fluid that
separated the drops at t = 0, squeezed into a draining film; it is in the positions,
not the rendering (benchmarks/two_drop_film.py). Panels share one scale and are aligned
on the leading front; the distance it has fallen is printed under each.

Data: positions_<t>.npy + velocities_<t>.npy written by

    bash docker/run_local.sh python benchmarks/two_suspensions_1M.py \\
        --near-op moments-v3 --snapshots --t-final 1.0 --out-dir figures/drop_1M/moments_v3/

(warp-free from here on: `python figures/drop_1m.py`).
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib_cache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm, colors as mcolors  # noqa: E402

TIMES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
FORCE = 9.81                                  # |F| per particle in two_suspensions_1M.py
U_STOKES = FORCE / (6.0 * math.pi)            # isolated-sphere speed, mu = a = 1
RADIUS = 1.0

# Camera: orthographic, looking at the cut face (normal -y) obliquely and from above.
# Near -45 deg the view runs along the initial lattice's diagonal and moire stripes
# appear in the t = 0 panel.
AZIMUTH_DEG = -55.0                           # direction of the camera in the x-y plane
ELEVATION_DEG = 22.0
LIGHT = np.array([-0.45, 0.70, 0.55])         # screen coords (right, up, toward camera)
MACRO = 0.35                                  # weight of the cloud-surface normal in diffuse
DEPTH_DARK = 0.20                             # strength of the depth-buffer darkening

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def camera_basis(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Rows: screen right, screen up, toward the camera (world z is up)."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    w = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    r = np.cross([0.0, 0.0, 1.0], w)
    r /= np.linalg.norm(r)
    u = np.cross(w, r)
    return np.stack([r, u, w])


def _shift(img: torch.Tensor, dy: int, dx: int, fill: float) -> torch.Tensor:
    """img shifted so that out[y, x] = img[y + dy, x + dx]."""
    H, W = img.shape
    out = torch.full_like(img, fill)
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    out[yd, xd] = img[ys, xs]
    return out


def _blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a 2D tensor (zero padding)."""
    k = int(math.ceil(3 * sigma))
    x = torch.arange(-k, k + 1, device=img.device, dtype=img.dtype)
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / g.sum()
    t = img[None, None]
    t = torch.nn.functional.conv2d(t, g.view(1, 1, 1, -1), padding=(0, k))
    t = torch.nn.functional.conv2d(t, g.view(1, 1, -1, 1), padding=(k, 0))
    return t[0, 0]


@torch.no_grad()
def render_spheres(q: np.ndarray, rgb: np.ndarray, px_per_unit: float, origin: tuple,
                   size: tuple, *, ss: int = 3, device: str = "cpu") -> np.ndarray:
    """Z-buffer render of spheres of radius RADIUS.

    q: (N, 3) camera coordinates (right, up, toward camera); rgb: (N, 3) in [0, 1];
    origin: camera coords (right, up) of the image's top-left corner; size: (H, W) of
    the output in pixels. Returns an (H, W, 4) RGBA float image (alpha = coverage).
    """
    H, W = size[0] * ss, size[1] * ss
    s = px_per_unit * ss
    rp = RADIUS * s
    k = int(math.ceil(rp))
    dev = torch.device(device)
    qt = torch.as_tensor(q, dtype=torch.float32, device=dev)
    px = (qt[:, 0] - origin[0]) * s
    py = (origin[1] - qt[:, 1]) * s
    w = qt[:, 2]
    wmin, wmax = float(w.min()) - 2 * RADIUS, float(w.max()) + 2 * RADIUS

    dyx = torch.stack(torch.meshgrid(torch.arange(-k, k + 1, device=dev),
                                     torch.arange(-k, k + 1, device=dev),
                                     indexing="ij"), -1).view(-1, 2)
    ID_BITS = 21
    assert len(q) < (1 << ID_BITS)
    DEPTH_MAX = (1 << 40) - 1
    zbuf = torch.full((H * W,), -1, dtype=torch.int64, device=dev)
    chunk = max(1, 24_000_000 // len(dyx))
    for c0 in range(0, len(q), chunk):
        sl = slice(c0, c0 + chunk)
        cx, cy = px[sl], py[sl]
        ix = torch.floor(cx)[:, None].long() + dyx[None, :, 1]
        iy = torch.floor(cy)[:, None].long() + dyx[None, :, 0]
        ddx = (ix.float() + 0.5 - cx[:, None]) / rp
        ddy = (iy.float() + 0.5 - cy[:, None]) / rp
        rho2 = ddx * ddx + ddy * ddy
        ok = (rho2 < 1.0) & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        depth = w[sl, None] + RADIUS * torch.sqrt(torch.clamp(1.0 - rho2, min=0.0))
        dq = ((depth - wmin) / (wmax - wmin) * DEPTH_MAX).long()
        ids = torch.arange(c0, c0 + len(cx), device=dev)[:, None].expand_as(dq)
        key = (dq << ID_BITS) | ids
        zbuf.scatter_reduce_(0, (iy * W + ix)[ok], key[ok], reduce="amax")

    hit = zbuf >= 0
    pid = (zbuf & ((1 << ID_BITS) - 1))[hit]
    pix = torch.nonzero(hit).squeeze(1)
    iy, ix = pix // W, pix % W
    nx = (ix.float() + 0.5 - px[pid]) / rp
    ny = -(iy.float() + 0.5 - py[pid]) / rp
    nz = torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=0.0))
    n = torch.stack([nx, ny, nz], -1)

    depth = torch.full((H * W,), float("nan"), device=dev)
    depth[pix] = w[pid] + RADIUS * nz
    depth = depth.view(H, W)
    mask = hit.view(H, W).float()

    # Two sets of normals: each sphere's own (texture, highlights) and the cloud's
    # surface, from the depth buffer smoothed over a few radii (so a cut face shades
    # as a flat plane and the outside of a drop as a curved one).
    sig_n = 2.5 * s
    Dm = _blur(torch.nan_to_num(depth, nan=0.0) * mask, sig_n) / _blur(mask, sig_n).clamp(min=1e-6)
    gx = (_shift(Dm, 0, 1, 0.0) - _shift(Dm, 0, -1, 0.0)) * (s / 2)    # dD/du (right)
    gy = (_shift(Dm, 1, 0, 0.0) - _shift(Dm, -1, 0, 0.0)) * (s / 2)    # dD/d(image down)
    nm = torch.stack([-gx, gy, torch.ones_like(gx)], -1).view(-1, 3)[pix]
    nm = nm / nm.norm(dim=1, keepdim=True)

    L = torch.as_tensor(LIGHT / np.linalg.norm(LIGHT), dtype=torch.float32, device=dev)
    Hv = L + torch.tensor([0.0, 0.0, 1.0], device=dev)
    Hv = Hv / Hv.norm()
    diff = MACRO * torch.clamp(nm @ L, min=0.0) + (1 - MACRO) * torch.clamp(n @ L, min=0.0)
    fill = MACRO * nm[:, 2] + (1 - MACRO) * n[:, 2]
    spec = torch.clamp(n @ Hv, min=0.0) ** 48

    # Screen-space ambient occlusion at two scales (particle and cluster), in world units.
    d0 = torch.nan_to_num(depth, nan=-1e9)
    ao = torch.ones(H, W, device=dev)
    NSAMP = 12
    for radius_u, reach_u, strength, phase in ((2.5, 4.0, 0.40, 0.0), (9.0, 14.0, 0.35, 0.5)):
        rpx = radius_u * s
        occ = torch.zeros(H, W, device=dev)
        for j in range(NSAMP):
            ang = 2 * math.pi * (j + phase) / NSAMP
            dy, dx = int(round(rpx * math.sin(ang))), int(round(rpx * math.cos(ang)))
            dd = _shift(d0, dy, dx, -1e9) - d0
            occ += torch.clamp(dd / reach_u, 0.0, 1.0) * (dd < 3 * reach_u).float()
        ao = ao * (1.0 - strength * occ / NSAMP)

    # Depth darkening (unsharp-masking the depth buffer): pixels behind their
    # surroundings, e.g. the gap between the drops and the inside of the cut.
    sig = 18.0 * s
    num = _blur(torch.nan_to_num(depth, nan=0.0) * mask, sig)
    den = _blur(mask, sig).clamp(min=1e-6)
    dd = (num / den - d0).clamp(min=0.0)
    dark = (1.0 - DEPTH_DARK * torch.tanh(dd / 25.0)).view(-1)[pix][:, None]

    base = torch.as_tensor(rgb, dtype=torch.float32, device=dev)[pid]
    occl = ao.view(-1)[pix][:, None] * dark
    col = base * (0.34 * occl + 0.58 * diff[:, None] * dark + 0.18 * fill[:, None] * occl)
    col = col + 0.14 * spec[:, None] * dark
    col = col.clamp(0, 1)

    img = torch.zeros(H * W, 4, device=dev)
    img[pix, :3] = col
    img[pix, 3] = 1.0
    img = img.view(H, W, 4)
    # Box-filter the supersampled image (premultiplied alpha).
    img = img.view(H // ss, ss, W // ss, ss, 4).mean(dim=(1, 3))
    a = img[..., 3:4]
    img[..., :3] = torch.where(a > 0, img[..., :3] / a.clamp(min=1e-6), img[..., :3])
    return img.cpu().numpy()


def load_snapshot(data_dir: Path, t: float):
    pos = np.load(data_dir / f"positions_{t:.1f}.npy").astype(np.float32)
    vel = np.load(data_dir / f"velocities_{t:.1f}.npy").astype(np.float32)
    return pos, vel


def main(data_dir: Path, out_stem: Path, *, dpi: int, ss: int, device: str,
         cmap_name: str, azimuth: float, elevation: float, times=TIMES) -> None:
    R = camera_basis(azimuth, elevation)
    snaps = [load_snapshot(data_dir, t) for t in times]
    z0_front = snaps[0][0][:, 2].min()

    speeds = [np.linalg.norm(v, axis=1) / U_STOKES for _, v in snaps]
    allsp = np.concatenate(speeds)
    vmin, vmax = np.percentile(allsp, [0.5, 99.5])
    vmin, vmax = 500 * math.floor(vmin / 500), 500 * math.ceil(vmax / 500)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)

    # Per-panel geometry in camera coordinates: cut away y < 0, centre each cloud on
    # its axis, align panels on the leading front (lowest particle).
    panels = []
    for (pos, _), sp in zip(snaps, speeds):
        centre = np.array([np.median(pos[:, 0]), np.median(pos[:, 1]), pos[:, 2].min()])
        rel = pos - centre
        keep = rel[:, 1] >= 0
        q = rel[keep] @ R.T
        panels.append(dict(q=q, rgb=cmap(norm(sp[keep]))[:, :3], fall=z0_front - pos[:, 2].min()))

    half_w = max(np.abs(p["q"][:, 0]).max() for p in panels) + 3 * RADIUS
    top = max(p["q"][:, 1].max() for p in panels) + 3 * RADIUS
    bot = min(p["q"][:, 1].min() for p in panels) - 3 * RADIUS

    # Figure layout (inches): six image columns, labels above/below, colour bar in the
    # empty space above the early, short clouds.
    fig_w = 6.5
    gap = 0.06
    margin_l, margin_r = 0.02, 0.02
    col_w = (fig_w - margin_l - margin_r - gap * (len(TIMES) - 1)) / len(TIMES)   # paper scale even for a subset
    px_per_unit = col_w * dpi / (2 * half_w)
    img_h = (top - bot) / (2 * half_w) * col_w
    lab_top, lab_bot = 0.20, 0.30
    fig_h = img_h + lab_top + lab_bot
    fig = plt.figure(figsize=(fig_w, fig_h))

    W_px = int(round(col_w * dpi))
    H_px = int(round(img_h * dpi))
    for i, (t, p) in enumerate(zip(times, panels)):
        print(f"rendering t = {t:.1f}: {len(p['q'])} particles, {H_px} x {W_px} px (x{ss})")
        img = render_spheres(p["q"], p["rgb"], px_per_unit, (-half_w, top), (H_px, W_px),
                             ss=ss, device=device)
        x0 = margin_l + i * (col_w + gap)
        ax = fig.add_axes([x0 / fig_w, lab_bot / fig_h, col_w / fig_w, img_h / fig_h])
        ax.imshow(img, interpolation="none", extent=(0, W_px, H_px, 0))
        ax.set_axis_off()
        cloud_top = (top - p["q"][:, 1].max()) / (top - bot)
        fig.text((x0 + col_w / 2) / fig_w, (lab_bot + img_h * (1 - cloud_top)) / fig_h + 0.012,
                 rf"$t = {t:.1f}$", ha="center", va="bottom", fontsize=8.5)
        fall = f"{-p['fall']:,.0f}".replace(",", "{,}").replace("-", "-\\!")
        fig.text((x0 + col_w / 2) / fig_w, (lab_bot - 0.05) / fig_h,
                 rf"$\Delta z = {fall}\,a$" if t > 0 else r"$\Delta z = 0$",
                 ha="center", va="top", fontsize=7.5, color="0.30")

    # Colour bar + scale bar in the empty top-left region.
    cb_w = 2 * col_w + gap - 0.35
    cax = fig.add_axes([(margin_l + 0.2) / fig_w, (fig_h - 0.42) / fig_h,
                        cb_w / fig_w, 0.07 / fig_h])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, width=0.4, length=2, pad=1.5)
    cb.ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}"))
    cb.set_label(r"$|\mathbf{V}|\,/\,U_{\mathrm{Stokes}}\ \ (\times 10^{3})$", fontsize=7.5,
                 labelpad=2)

    # Scale bar (horizontal lengths are not foreshortened) and gravity arrow.
    bar_units = 200.0
    bar_in = bar_units * px_per_unit / dpi
    y_bar = fig_h - 0.95
    x_bar = margin_l + 0.2
    fig.add_artist(matplotlib.lines.Line2D(
        [x_bar / fig_w, (x_bar + bar_in) / fig_w], [y_bar / fig_h] * 2,
        color="0.15", lw=1.2, solid_capstyle="butt"))
    fig.text((x_bar + bar_in / 2) / fig_w, (y_bar - 0.04) / fig_h, rf"${bar_units:.0f}\,a$",
             ha="center", va="top", fontsize=7.5)
    x_g = x_bar + bar_in + 0.35
    fig.add_artist(matplotlib.patches.FancyArrowPatch(
        (x_g / fig_w, (y_bar + 0.12) / fig_h), (x_g / fig_w, (y_bar - 0.16) / fig_h),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=1.0, color="0.15"))
    fig.text((x_g + 0.05) / fig_w, (y_bar - 0.02) / fig_h, r"$\mathbf{g}$",
             ha="left", va="center", fontsize=8)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=dpi)
    print(f"wrote {out_stem.with_suffix('.pdf')}  ({fig_w:.2f} x {fig_h:.2f} in)")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "figures/drop_1M/moments_v3")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "figures/img_drop_1m",
                    help="output stem; writes <stem>.pdf (default %(default)s)")
    ap.add_argument("--dpi", type=int, default=450,
                    help="raster resolution of the renders (default %(default)s: ~3 MB PDF)")
    ap.add_argument("--ss", type=int, default=3, help="supersampling factor per axis")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cmap", default="viridis",
                    help="speed colour map (default %(default)s, as Fig 9)")
    ap.add_argument("--azimuth", type=float, default=AZIMUTH_DEG)
    ap.add_argument("--elevation", type=float, default=ELEVATION_DEG)
    ap.add_argument("--times", type=float, nargs="+", default=TIMES,
                    help="snapshot times (default: the paper's six); fewer for a quick look")
    a = ap.parse_args()
    main(a.data_dir, a.out, dpi=a.dpi, ss=a.ss, device=a.device, cmap_name=a.cmap,
         azimuth=a.azimuth, elevation=a.elevation, times=tuple(a.times))
