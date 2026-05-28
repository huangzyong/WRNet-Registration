#!/usr/bin/env python3
import os
import argparse
import numpy as np
import SimpleITK as sitk

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_nii(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # scalar: [z,y,x], vector: [z,y,x,3]
    meta = {
        "spacing": img.GetSpacing(),   # (sx,sy,sz) in ITK order
        "origin": img.GetOrigin(),
        "direction": img.GetDirection(),
        "size": img.GetSize(),
    }
    return arr, meta


def auto_window(vol, lo=1, hi=99):
    v0 = float(np.percentile(vol, lo))
    v1 = float(np.percentile(vol, hi))
    if v1 <= v0:
        v0, v1 = float(vol.min()), float(vol.max() + 1e-6)
    return v0, v1


def flow_magnitude(flow, spacing=(1.0, 1.0, 1.0), in_mm=True):
    # flow: [z,y,x,3] with components (dx,dy,dz) in voxel units
    f = flow.astype(np.float32).copy()
    if in_mm:
        sx, sy, sz = spacing
        f[..., 0] *= sx
        f[..., 1] *= sy
        f[..., 2] *= sz
    return np.sqrt(np.sum(f * f, axis=-1))


def jacobian_det_from_disp(flow):
    """
    det(J) for phi = Id + disp.
    flow: [z,y,x,3] (dx,dy,dz) in voxel units
    """
    u = flow[..., 0]
    v = flow[..., 1]
    w = flow[..., 2]

    du_dz, du_dy, du_dx = np.gradient(u)
    dv_dz, dv_dy, dv_dx = np.gradient(v)
    dw_dz, dw_dy, dw_dx = np.gradient(w)

    J11 = 1.0 + du_dx
    J12 = du_dy
    J13 = du_dz

    J21 = dv_dx
    J22 = 1.0 + dv_dy
    J23 = dv_dz

    J31 = dw_dx
    J32 = dw_dy
    J33 = 1.0 + dw_dz

    det = (
        J11 * (J22 * J33 - J23 * J32)
        - J12 * (J21 * J33 - J23 * J31)
        + J13 * (J21 * J32 - J22 * J31)
    )
    return det.astype(np.float32)


def draw_deform_grid(ax, flow2d_x, flow2d_y, step=18, color="white", lw=0.8, alpha=0.85):
    """
    在 2D slice 上画变形网格（把规则网格点 (x,y) 加上位移得到 (x+dx, y+dy)）。
    flow2d_x/flow2d_y: shape [H,W]，单位=像素/voxel
    """
    H, W = flow2d_x.shape
    ys = np.arange(0, H, step)
    xs = np.arange(0, W, step)

    # horizontal
    for y in ys:
        xcoords = np.arange(W)
        ycoords = np.full(W, y)
        nx = xcoords + flow2d_x[y, :]
        ny = ycoords + flow2d_y[y, :]
        ax.plot(nx, ny, color=color, lw=lw, alpha=alpha)

    # vertical
    for x in xs:
        ycoords = np.arange(H)
        xcoords = np.full(H, x)
        nx = xcoords + flow2d_x[:, x]
        ny = ycoords + flow2d_y[:, x]
        ax.plot(nx, ny, color=color, lw=lw, alpha=alpha)


def main():
    parser = argparse.ArgumentParser("Flow |u| + grid and Jacobian det visualization (paper-style)")
    parser.add_argument("--mr", type=str, default='/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave/RDP_wave_Jan10-11-11-17/visual_explanation/S09_feature_act.nii.gz', help="MR_image.nii.gz path (scalar 3D)")
    parser.add_argument("--flow", type=str, default='/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave/RDP_wave_Jan10-11-11-17/visual_explanation/S09_flow.nii.gz', help="flow.nii.gz path (vector 3D, z,y,x,3)")
    parser.add_argument("--out", type=str, default='/home/hzy/Projects/MICCAI-25/code/visual/imgs/visual.png', help="output png path")
    parser.add_argument("--idx", type=int, nargs="+", default=[37, 72, 108], help="axial slice indices (z)")
    parser.add_argument("--grid_step", type=int, default=10, help="grid spacing in pixels")
    parser.add_argument("--alpha", type=float, default=1.0, help="alpha for flow magnitude overlay")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--mag_pmin", type=float, default=5.0, help="flow mag vmin percentile")
    parser.add_argument("--mag_pmax", type=float, default=99.0, help="flow mag vmax percentile")
    parser.add_argument("--jac_vmin", type=float, default=0.5, help="jacobian det vmin")
    parser.add_argument("--jac_vmax", type=float, default=1.5, help="jacobian det vmax")
    args = parser.parse_args()

    mr, meta = read_nii(args.mr)
    flow, _ = read_nii(args.flow)

    if flow.ndim != 4 or flow.shape[-1] != 3:
        raise ValueError(f"flow shape must be [z,y,x,3], got {flow.shape}")

    # Compute maps
    spacing = meta["spacing"]  # (sx,sy,sz)
    mag = flow_magnitude(flow, spacing=spacing, in_mm=True)
    jac = jacobian_det_from_disp(flow)

    # stats for caption/debug
    fold_ratio = float((jac <= 0).mean())

    # windows
    mr_vmin, mr_vmax = auto_window(mr, 1, 99)
    mag_vmin = float(np.percentile(mag, args.mag_pmin))
    mag_vmax = float(np.percentile(mag, args.mag_pmax))
    if mag_vmax <= mag_vmin:
        mag_vmax = mag_vmin + 1e-6

    # mr = np.ones_like(mr)

    # Layout: 2 rows x N cols
    idxs = flow.shape[1] // 2 # D
    ncol = len(idxs)
    fig = plt.figure(figsize=(8, 5), dpi=150)
    gs = fig.add_gridspec(2, ncol, wspace=0.03, hspace=0.10)

    for c, z in enumerate(idxs):
        # --- Row 1: Flow |u| + grid on MR ---
        ax1 = fig.add_subplot(gs[0, c])
        sl_mr = mr[z]
        sl_mag = mag[z]
        sl_flow = flow[z]  # [y,x,3]
        # sl_mag = np.rot90(sl_mag, 2)
        ax1.imshow(sl_mr, cmap="gray", vmin=mr_vmin, vmax=mr_vmax, interpolation="nearest")
        # im_mag = ax1.imshow(sl_mag, cmap="gray",  # inferno
        #                     vmin=mag_vmin, vmax=mag_vmax,
        #                     alpha=args.alpha, interpolation="nearest")
        im_mag = ax1.imshow(sl_mr, cmap="jet",  # inferno
                            vmin=0, vmax=0.5,
                            alpha=args.alpha, interpolation="nearest")
        # axial plane: in-plane displacement use dx,dy
        fx = sl_flow[:, :, 0]  # dx
        fy = sl_flow[:, :, 1]  # dy
        draw_deform_grid(ax1, fx, fy, step=args.grid_step, color="white", lw=0.8, alpha=0.85)

        ax1.set_title(f"idx{z}", fontsize=12)
        ax1.set_xticks([]); ax1.set_yticks([])
        for s in ax1.spines.values():
            s.set_visible(False)
        if c == 0:
            ax1.text(-0.06, 0.5, "Flow |u| (mm) + grid",
                     transform=ax1.transAxes, rotation=90,
                     ha="right", va="center", fontsize=13, fontweight="bold")

        # --- Row 2: Jacobian det ---
        ax2 = fig.add_subplot(gs[1, c])
        sl_j = jac[z]
        # sl_j = np.rot90(sl_j, 2)
        im_j = ax2.imshow(sl_j, cmap="gray",  # coolwarm
                          vmin=args.jac_vmin, vmax=args.jac_vmax,
                          interpolation="nearest")
        ax2.set_xticks([]); ax2.set_yticks([])
        for s in ax2.spines.values():
            s.set_visible(False)
        if c == 0:
            ax2.text(-0.06, 0.5, "Jacobian det",
                     transform=ax2.transAxes, rotation=90,
                     ha="right", va="center", fontsize=13, fontweight="bold")
            ax2.text(0.02, -0.10, f"Folding ratio (det<=0): {fold_ratio:.6f}",
                     transform=ax2.transAxes, ha="left", va="top", fontsize=10)

    # Optional: add small colorbars (paper-friendly)
    # Flow colorbar (top row)
    cax1 = fig.add_axes([0.92, 0.56, 0.015, 0.30])
    cb1 = fig.colorbar(im_mag, cax=cax1)
    cb1.ax.tick_params(labelsize=9)
    cb1.set_label("|u| (mm)", fontsize=10)

    # Jacobian colorbar (bottom row)
    cax2 = fig.add_axes([0.92, 0.13, 0.015, 0.30])
    cb2 = fig.colorbar(im_j, cax=cax2)
    cb2.ax.tick_params(labelsize=9)
    cb2.set_label("det(J)", fontsize=10)

    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()