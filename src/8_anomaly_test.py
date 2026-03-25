#!/usr/bin/env python3
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def tikhonov_svd(J, dv, lam):
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    Ut_dv = U.T @ dv
    filt = s / (s**2 + lam**2)
    x = Vt.T @ (filt * Ut_dv)
    return x


def as_grid(v):
    n = v.size
    side = int(np.sqrt(n))
    if side * side == n:
        return v.reshape(side, side)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--J", default="data/J_regions.npy")
    ap.add_argument("--lam", type=float, default=None, help="Lambda to use (if omitted, tries to read 8 summary)")
    ap.add_argument("--noise", type=float, default=0.01, help="Noise level relative to ||dv|| (e.g., 0.01 = 1%)")
    ap.add_argument("--hot_region", type=int, default=120, help="Index of anomaly region (0..n-1)")
    ap.add_argument("--amp", type=float, default=1.0, help="Anomaly amplitude (arbitrary)")
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--summary", default="data/8_recons/8_lambda_sweep_summary.npy")
    args = ap.parse_args()

    ensure_dir(args.figdir)

    J = np.load(args.J)
    m, n = J.shape

    lam = args.lam
    if lam is None and os.path.exists(args.summary):
        summ = np.load(args.summary, allow_pickle=True).item()
        lam = float(summ["best_lambda"])
    if lam is None:
        lam = 1e-2  # fallback
        print("No λ provided and no summary found; using fallback λ=1e-2")

    # Ground truth anomaly (one-hot)
    x_true = np.zeros(n)
    idx = int(np.clip(args.hot_region, 0, n - 1))
    x_true[idx] = args.amp

    dv_clean = J @ x_true
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(m)
    noise = noise / (np.linalg.norm(noise) + 1e-12)
    dv = dv_clean + args.noise * np.linalg.norm(dv_clean) * noise

    x_hat = tikhonov_svd(J, dv, lam)

    # Plot truth vs recon (grid if possible)
    gt_grid = as_grid(x_true)
    rh_grid = as_grid(x_hat)

    if gt_grid is not None and rh_grid is not None:
        plt.figure()
        plt.imshow(gt_grid, aspect="equal")
        plt.title("Anomaly truth (grid view)")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(os.path.join(args.figdir, "8_anomaly_truth.png"), dpi=200)
        plt.close()

        plt.figure()
        plt.imshow(rh_grid, aspect="equal")
        plt.title(f"Reconstruction (λ={lam:.3e}, noise={args.noise:.3f})")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(os.path.join(args.figdir, "8_anomaly_recon.png"), dpi=200)
        plt.close()

        plt.figure()
        plt.plot(gt_grid.ravel(), label="truth")
        plt.plot(rh_grid.ravel(), label="recon")
        plt.title("Truth vs Recon (flattened)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.figdir, "8_anomaly_truth_vs_recon.png"), dpi=200)
        plt.close()
    else:
        plt.figure()
        plt.plot(x_true, label="truth")
        plt.plot(x_hat, label="recon")
        plt.title(f"Truth vs Recon (λ={lam:.3e})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.figdir, "8_anomaly_truth_vs_recon.png"), dpi=200)
        plt.close()

    print(" 8 anomaly test done ✅")
    print(f"Used λ = {lam:.3e}")
    print(f"Hot region = {idx}")
    print(f"Saved figures to: {args.figdir}")


if __name__ == "__main__":
    main()
