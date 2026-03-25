#!/usr/bin/env python3
import argparse, os, csv
import numpy as np

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def tikhonov_svd(J, dv, lam):
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    Ut_dv = U.T @ dv
    filt = s / (s**2 + lam**2)
    return Vt.T @ (filt * Ut_dv)

def idx_to_rc(i, side): return i//side, i%side
def rc_to_idx(r,c,side): return r*side+c

def neighborhood(i, side, rad=1):
    r,c = idx_to_rc(i, side)
    out=[]
    for rr in range(max(0,r-rad), min(side,r+rad+1)):
        for cc in range(max(0,c-rad), min(side,c+rad+1)):
            out.append(rc_to_idx(rr,cc,side))
    return np.array(out, dtype=int)

def localization_score(x, hot, side):
    xp = np.maximum(x, 0)
    imax = int(np.argmax(xp))
    hr,hc = idx_to_rc(hot, side)
    mr,mc = idx_to_rc(imax, side)
    dist = abs(hr-mr) + abs(hc-mc)
    tom = float(xp[hot] / (np.max(xp) + 1e-12))
    nb = neighborhood(hot, side, rad=1)
    frac = float(np.sum(xp[nb]) / (np.sum(xp) + 1e-12))
    score = (1.0 / (1.0 + dist)) * tom * (0.5 + 0.5*frac)
    return score, dist, tom, frac, imax

def make_anomaly_dv(J, hot, amp, noise, seed=0):
    m, n = J.shape
    x_true = np.zeros(n); x_true[hot] = amp
    dv_clean = J @ x_true
    if noise <= 0:
        return dv_clean, x_true
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(m)
    z = z / (np.linalg.norm(z) + 1e-12)
    dv = dv_clean + noise * np.linalg.norm(dv_clean) * z
    return dv, x_true

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--J", default="data/J_regions.npy")
    ap.add_argument("--hots", default="40,120,200", help="comma-separated region indices")
    ap.add_argument("--noises", default="0.0,0.01,0.03", help="comma-separated noise levels")
    ap.add_argument("--amp", type=float, default=1.0)
    ap.add_argument("--lam_min", type=float, default=1e-4)
    ap.add_argument("--lam_max", type=float, default=1e+0)
    ap.add_argument("--nlams", type=int, default=12)
    ap.add_argument("--out_csv", default="results/10_robustness.csv")
    args = ap.parse_args()

    ensure_dir(os.path.dirname(args.out_csv) or ".")
    J = np.load(args.J)
    m, n = J.shape
    side = int(np.sqrt(n))
    assert side*side == n, "Expected n=256 (16x16)."

    hots = [int(x.strip()) for x in args.hots.split(",")]
    noises = [float(x.strip()) for x in args.noises.split(",")]
    lams = np.logspace(np.log10(args.lam_min), np.log10(args.lam_max), args.nlams)

    rows = []
    for hot in hots:
        hot = int(np.clip(hot, 0, n-1))
        for noise in noises:
            dv, _ = make_anomaly_dv(J, hot, args.amp, noise, seed=0)

            best = None
            for lam in lams:
                x = tikhonov_svd(J, dv, lam)
                score, dist, tom, frac, imax = localization_score(x, hot, side)
                if (best is None) or (score > best["score"]):
                    best = dict(lam=float(lam), score=float(score), dist=int(dist),
                                true_over_max=float(tom), nb_frac=float(frac),
                                argmax=int(imax))

            hr,hc = idx_to_rc(hot, side)
            mr,mc = idx_to_rc(best["argmax"], side)

            rows.append({
                "hot": hot, "hot_r": hr, "hot_c": hc,
                "noise": noise,
                "best_lambda": best["lam"],
                "score": best["score"],
                "peak_error_manhattan": best["dist"],
                "argmax": best["argmax"], "argmax_r": mr, "argmax_c": mc,
                "true_over_max": best["true_over_max"],
                "nb_energy_frac(rad=1)": best["nb_frac"],
            })

            print(f"done: hot={hot} noise={noise:.3f} bestλ={best['lam']:.3e} err={best['dist']} tom={best['true_over_max']:.3f} nb={best['nb_frac']:.3f}")

    # write CSV
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved CSV ✅ {args.out_csv}")

if __name__ == "__main__":
    main()
