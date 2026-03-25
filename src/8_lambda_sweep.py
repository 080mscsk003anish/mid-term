#!/usr/bin/env python3
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def tikhonov_svd(J, dv, lam):
    """
    Solve min_x ||Jx - dv||^2 + lam^2 ||x||^2 using SVD.
    This is stable and fast for your sizes (m~224, n~256).
    """
    U, s, Vt = np.linalg.svd(J, full_matrices=False)  # J = U diag(s) Vt
    Ut_dv = U.T @ dv
    filt = s / (s**2 + lam**2)
    x = Vt.T @ (filt * Ut_dv)
    return x


def lcurve_metrics(J, dv, x):
    r = np.linalg.norm(J @ x - dv)  # residual norm
    s = np.linalg.norm(x)           # solution norm
    return r, s


def lcurve_corner(lams, r_norms, s_norms):
    """
    Pick L-curve corner by max discrete curvature in log-log space.
    Returns index of best lambda.
    """
    lr = np.log(r_norms)
    ls = np.log(s_norms)

    # Discrete curvature estimate using 3-point formula
    # curvature k ~ |(x'y'' - y'x'')| / (x'^2 + y'^2)^(3/2)
    # Use central differences on parameter t = index.
    kappa = np.zeros_like(lams, dtype=float)
    for i in range(1, len(lams) - 1):
        x1, x2, x3 = lr[i - 1], lr[i], lr[i + 1]
        y1, y2, y3 = ls[i - 1], ls[i], ls[i + 1]

        x_prime = 0.5 * (x3 - x1)
        y_prime = 0.5 * (y3 - y1)
        x_bis = (x3 - 2 * x2 + x1)
        y_bis = (y3 - 2 * y2 + y1)

        denom = (x_prime**2 + y_prime**2) ** 1.5
        if denom > 0:
            kappa[i] = abs(x_prime * y_bis - y_prime * x_bis) / denom

    best_i = int(np.argmax(kappa))
    # Avoid edge picks if numerical issues: clamp to interior if needed
    best_i = min(max(best_i, 1), len(lams) - 2)
    return best_i, kappa


def save_grid_image(vec, out_png, title):
    """
    Visualize 256-region vector as a 16x16 grid (simple + robust).
    If n != 256, falls back to a 1D plot.
    """
    plt.figure()
    n = vec.size
    side = int(np.sqrt(n))
    if side * side == n:
        img = vec.reshape(side, side)
        plt.imshow(img, aspect="equal")
        plt.colorbar()
    else:
        plt.plot(vec)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--J", default="data/J_regions.npy", help="Path to J matrix (m x n)")
    ap.add_argument("--dv", default="data/dv.npy", help="Path to delta-v vector (m,)")
    ap.add_argument("--nlams", type=int, default=10, help="How many lambdas to sweep")
    ap.add_argument("--lam_min", type=float, default=1e-4, help="Min lambda (logspace)")
    ap.add_argument("--lam_max", type=float, default=1e+1, help="Max lambda (logspace)")
    ap.add_argument("--figdir", default="figures", help="Where to save figures")
    ap.add_argument("--outdir", default="data/8_recons", help="Where to save recon arrays")
    args = ap.parse_args()

    ensure_dir(args.figdir)
    ensure_dir(args.outdir)

    if not os.path.exists(args.J):
        raise FileNotFoundError(f"Missing J file: {args.J}")
    if not os.path.exists(args.dv):
        raise FileNotFoundError(
            f"Missing dv file: {args.dv}\n"
            "Tip: create dv = v1 - v0 (or whatever your pipeline uses) and save as data/dv.npy"
        )

    J = np.load(args.J)
    dv = np.load(args.dv).reshape(-1)

    if J.shape[0] != dv.size:
        raise ValueError(f"Shape mismatch: J is {J.shape}, dv is {dv.shape}")

    lams = np.logspace(np.log10(args.lam_min), np.log10(args.lam_max), args.nlams)

    recons = []
    r_norms = []
    s_norms = []

    for lam in lams:
        x = tikhonov_svd(J, dv, lam)
        r, s = lcurve_metrics(J, dv, x)
        recons.append(x)
        r_norms.append(r)
        s_norms.append(s)

        tag = f"{lam:.3e}".replace("+", "")
        np.save(os.path.join(args.outdir, f"recon_lam_{tag}.npy"), x)

    recons = np.array(recons)
    r_norms = np.array(r_norms)
    s_norms = np.array(s_norms)

    best_i, kappa = lcurve_corner(lams, r_norms, s_norms)
    best_lam = float(lams[best_i])
    best_x = recons[best_i]

    # --- Plot L-curve ---
    plt.figure()
    plt.loglog(r_norms, s_norms, marker="o")
    plt.scatter([r_norms[best_i]], [s_norms[best_i]], marker="x", s=120)
    plt.xlabel("Residual norm ||Jx - dv||")
    plt.ylabel("Solution norm ||x||")
    plt.title(f"L-curve (best λ = {best_lam:.3e})")
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "8_Lcurve.png"), dpi=200)
    plt.close()

    # --- Plot norms vs lambda ---
    plt.figure()
    plt.loglog(lams, r_norms, marker="o", label="Residual norm")
    plt.loglog(lams, s_norms, marker="o", label="Solution norm")
    plt.scatter([best_lam], [r_norms[best_i]], marker="x", s=120)
    plt.scatter([best_lam], [s_norms[best_i]], marker="x", s=120)
    plt.xlabel("λ")
    plt.ylabel("Norm")
    plt.title("λ sweep norms")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "8_lambda_vs_norms.png"), dpi=200)
    plt.close()

    # --- Recon “images” (grid view) ---
    save_grid_image(
        best_x,
        os.path.join(args.figdir, "8_best_recon_grid.png"),
        title=f"Best recon (λ={best_lam:.3e})",
    )

    # Save summary
    summary = {
        "best_lambda": best_lam,
        "lambdas": lams,
        "residual_norms": r_norms,
        "solution_norms": s_norms,
        "kappa": kappa,
        "best_index": best_i,
    }
    np.save(os.path.join(args.outdir, "8_lambda_sweep_summary.npy"), summary, allow_pickle=True)

    print(" 8 λ-sweep done ✅")
    print(f"Best λ (L-curve corner): {best_lam:.3e}")
    print(f"Saved figures to: {args.figdir}")
    print(f"Saved recons to: {args.outdir}")


if __name__ == "__main__":
    main()
