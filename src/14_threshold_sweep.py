#!/usr/bin/env python3
import argparse, os
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", default="data/9_laplacian_recon.npy")
    ap.add_argument("--out", default="figures/14_area_vs_threshold.png")
    args = ap.parse_args()

    ensure_dir(os.path.dirname(args.out) or ".")
    x = np.load(args.x).reshape(-1)
    xp = np.maximum(x, 0)
    peak = np.max(xp) + 1e-12

    thrs = np.linspace(0.10, 0.60, 11)
    areas = []
    for t in thrs:
        thr = t * peak
        areas.append(int(np.sum(xp > thr)))

    plt.figure()
    plt.plot(thrs, areas, marker="o")
    plt.xlabel("threshold fraction (× max)")
    plt.ylabel("area above threshold (regions)")
    plt.title("Edema area stability vs threshold")
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
