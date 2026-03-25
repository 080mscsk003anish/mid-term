#!/usr/bin/env python3
import argparse, os
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dv", default="data/dv_real.npy")
    ap.add_argument("--x", default="data/9_laplacian_recon.npy")
    ap.add_argument("--J", default="data/J_regions.npy")
    ap.add_argument("--thr_frac", type=float, default=0.30)
    ap.add_argument("--out", default="figures/14_panel.png")
    args = ap.parse_args()

    ensure_dir(os.path.dirname(args.out) or ".")

    dv = np.load(args.dv).reshape(-1)
    x = np.load(args.x).reshape(-1)
    J = np.load(args.J)

    n = x.size
    side = int(np.sqrt(n))

    # mask from recon
    xp = np.maximum(x, 0)
    thr = args.thr_frac * (np.max(xp) + 1e-12)
    mask = (xp > thr).astype(float)

    # sensitivity proxy per region: column norm of J
    sens = np.linalg.norm(J, axis=0)
    sens = sens / (np.max(sens) + 1e-12)

    # dv plot: try reshape if square-ish, else line plot
    m = dv.size
    dv_abs = np.abs(dv)

    plt.figure(figsize=(14,4))

    # 1) dv view
    plt.subplot(1,4,1)
    sq = int(np.sqrt(m))
    if sq*sq == m:
        plt.imshow(dv.reshape(sq,sq), aspect="equal")
        plt.title("Δv (reshaped)")
        plt.colorbar(fraction=0.046, pad=0.04)
    else:
        plt.plot(dv)
        plt.title("Δv (vector)")
        plt.xlabel("measurement index")

    # 2) recon
    plt.subplot(1,4,2)
    plt.imshow(x.reshape(side,side), aspect="equal")
    plt.title("Recon x (Laplacian)")
    plt.colorbar(fraction=0.046, pad=0.04)

    # 3) edema mask
    plt.subplot(1,4,3)
    plt.imshow(mask.reshape(side,side), aspect="equal")
    plt.title(f"Mask (>{args.thr_frac:.2f}×max)")
    plt.colorbar(fraction=0.046, pad=0.04)

    # 4) sensitivity map
    plt.subplot(1,4,4)
    plt.imshow(sens.reshape(side,side), aspect="equal")
    plt.title("Sensitivity (||J_col||)")
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
