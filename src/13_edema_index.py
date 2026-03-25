#!/usr/bin/env python3
import argparse, os
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", default="data/9_laplacian_recon.npy")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--thr_frac", type=float, default=0.30, help="threshold = thr_frac * max(x_pos)")
    args = ap.parse_args()

    ensure_dir(args.figdir)

    x = np.load(args.x).reshape(-1)
    n = x.size
    side = int(np.sqrt(n))

    xp = np.maximum(x, 0)
    peak = float(np.max(xp))
    idx_sorted = np.argsort(xp)[::-1]
    topk_mass = float(np.sum(xp[idx_sorted[:args.k]]))
    pos_energy = float(np.sum(xp))

    if pos_energy > 0:
        centroid = float(np.sum(np.arange(n) * xp) / pos_energy)
    else:
        centroid = float("nan")

    thr = args.thr_frac * (peak + 1e-12)
    area = int(np.sum(xp > thr))

    # save a threshold mask plot
    mask = (xp > thr).astype(float)
    plt.figure()
    plt.imshow(mask.reshape(side, side), aspect="equal")
    plt.title(f"Edema mask (thr={args.thr_frac:.2f}*max, area={area})")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "13_edema_mask.png"), dpi=200)
    plt.close()

    print(" 13 Edema Index ")
    print(f"peak = {peak:.4g}")
    print(f"top{args.k}_mass = {topk_mass:.4g}")
    print(f"positive_energy = {pos_energy:.4g}")
    print(f"centroid_index = {centroid:.2f}")
    print(f"threshold = {thr:.4g}  (thr_frac={args.thr_frac})")
    print(f"area_above_threshold = {area} regions")
    print("Saved: figures/13_edema_mask.png")

if __name__ == "__main__":
    main()
