#!/usr/bin/env python3
import argparse, os
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def build_grid_laplacian(n=256):
    side = int(np.sqrt(n))
    assert side * side == n, "n must be perfect square (expected 256=16x16)."
    L = np.zeros((n, n), dtype=float)

    def idx(r, c): return r * side + c

    for r in range(side):
        for c in range(side):
            i = idx(r, c)
            nbrs = []
            if r > 0: nbrs.append(idx(r-1, c))
            if r < side-1: nbrs.append(idx(r+1, c))
            if c > 0: nbrs.append(idx(r, c-1))
            if c < side-1: nbrs.append(idx(r, c+1))

            L[i, i] = len(nbrs)
            for j in nbrs:
                L[i, j] = -1.0
    return L

def solve_laplacian_tikhonov(J, dv, lam, L):
    # Solve (J^T J + lam^2 L^T L)x = J^T dv
    A = J.T @ J + (lam**2) * (L.T @ L)
    b = J.T @ dv
    x = np.linalg.solve(A, b)
    return x

def save_grid(vec, path, title):
    n = vec.size
    side = int(np.sqrt(n))
    plt.figure()
    plt.imshow(vec.reshape(side, side), aspect="equal")
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def metrics(x, topk=10):
    xp = np.maximum(x, 0)
    peak = float(np.max(xp))
    idxs = np.argsort(xp)[::-1]
    topk_mass = float(np.sum(xp[idxs[:topk]]))
    if xp.sum() > 0:
        centroid = float(np.sum(np.arange(xp.size) * xp) / np.sum(xp))
    else:
        centroid = float("nan")
    return peak, topk_mass, centroid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--J", default="data/J_regions.npy")
    ap.add_argument("--dv", default="data/dv.npy")
    ap.add_argument("--lam", type=float, default=7.743e-01)
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--out", default="data/9_laplacian_recon.npy")
    args = ap.parse_args()

    ensure_dir(args.figdir)
    J = np.load(args.J)
    dv = np.load(args.dv).reshape(-1)

    L = build_grid_laplacian(J.shape[1])
    x = solve_laplacian_tikhonov(J, dv, args.lam, L)
    np.save(args.out, x)

    save_grid(x, os.path.join(args.figdir, "9_laplacian_recon_grid.png"),
              f"Laplacian recon (λ={args.lam:.3e})")

    peak, topk_mass, centroid = metrics(x, topk=10)
    print(" 9 Laplacian recon done ✅")
    print(f"λ = {args.lam:.3e}")
    print(f"Metrics: peak={peak:.4g}, top10_mass={topk_mass:.4g}, centroid_index={centroid:.2f}")
    print("Saved figure: figures/9_laplacian_recon_grid.png")
    print(f"Saved recon: {args.out}")

if __name__ == "__main__":
    main()
