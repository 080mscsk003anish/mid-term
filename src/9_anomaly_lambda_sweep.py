#!/usr/bin/env python3
import argparse, os
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def tikhonov_svd(J, dv, lam):
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    Ut_dv = U.T @ dv
    filt = s / (s**2 + lam**2)
    return Vt.T @ (filt * Ut_dv)

def idx_to_rc(i, side=16):
    return i // side, i % side

def rc_to_idx(r, c, side=16):
    return r * side + c

def neighborhood_indices(i, side=16, rad=1):
    r, c = idx_to_rc(i, side)
    idxs = []
    for rr in range(max(0, r-rad), min(side, r+rad+1)):
        for cc in range(max(0, c-rad), min(side, c+rad+1)):
            idxs.append(rc_to_idx(rr, cc, side))
    return np.array(idxs, dtype=int)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--J", default="data/J_regions.npy")
    ap.add_argument("--hot", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--amp", type=float, default=1.0)
    ap.add_argument("--lam_min", type=float, default=1e-4)
    ap.add_argument("--lam_max", type=float, default=1e+0)
    ap.add_argument("--nlams", type=int, default=12)
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--outdir", default="data/9_anomaly_sweep")
    args = ap.parse_args()

    ensure_dir(args.figdir); ensure_dir(args.outdir)

    J = np.load(args.J)
    m, n = J.shape
    hot = int(np.clip(args.hot, 0, n-1))

    # build synthetic anomaly dv (same idea as 8_anomaly_test)
    x_true = np.zeros(n); x_true[hot] = args.amp
    dv_clean = J @ x_true
    rng = np.random.default_rng(0)
    z = rng.standard_normal(m)
    z = z / (np.linalg.norm(z) + 1e-12)
    dv = dv_clean + args.noise * np.linalg.norm(dv_clean) * z

    # sweep lambdas
    lams = np.logspace(np.log10(args.lam_min), np.log10(args.lam_max), args.nlams)

    nb = neighborhood_indices(hot, side=int(np.sqrt(n)), rad=1)

    scores = []
    argmax_dist = []
    true_over_max = []
    nb_energy_frac = []

    side = int(np.sqrt(n))
    ht_r, ht_c = idx_to_rc(hot, side)

    for lam in lams:
        x = tikhonov_svd(J, dv, lam)
        xp = np.maximum(x, 0)

        imax = int(np.argmax(xp))
        r, c = idx_to_rc(imax, side)
        dist = abs(r - ht_r) + abs(c - ht_c)

        tom = float(xp[hot] / (np.max(xp) + 1e-12))
        frac = float(np.sum(xp[nb]) / (np.sum(xp) + 1e-12))

        # one combined score: prefer correct peak and concentrated energy
        score = (1.0 / (1.0 + dist)) * tom * (0.5 + 0.5*frac)

        scores.append(score)
        argmax_dist.append(dist)
        true_over_max.append(tom)
        nb_energy_frac.append(frac)

        np.save(os.path.join(args.outdir, f"x_lam_{lam:.3e}.npy".replace("+","")), x)

    scores = np.array(scores)
    best_i = int(np.argmax(scores))
    best_lam = float(lams[best_i])

    # plots
    plt.figure()
    plt.semilogx(lams, scores, marker="o")
    plt.scatter([best_lam], [scores[best_i]], marker="x", s=120)
    plt.xlabel("λ"); plt.ylabel("localization score")
    plt.title(f"Best λ={best_lam:.3e} (hot={hot})")
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "9_anomaly_lambda_score.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.semilogx(lams, argmax_dist, marker="o")
    plt.scatter([best_lam], [argmax_dist[best_i]], marker="x", s=120)
    plt.xlabel("λ"); plt.ylabel("Manhattan dist(argmax, truth)")
    plt.title("Peak location error vs λ")
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "9_anomaly_peak_error.png"), dpi=200)
    plt.close()

    print(" 9 anomaly λ-sweep done ✅")
    print(f"Best λ by localization score: {best_lam:.3e}")
    print(f"Saved: figures/9_anomaly_lambda_score.png")
    print(f"Saved: figures/9_anomaly_peak_error.png")
    print(f"Saved recon vectors in: {args.outdir}")

if __name__ == "__main__":
    main()
 