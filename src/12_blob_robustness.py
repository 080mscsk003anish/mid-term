#!/usr/bin/env python3
import argparse, os, csv
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def idx_to_rc(i, side): return i // side, i % side
def rc_to_idx(r, c, side): return r * side + c

def neighborhood_indices(center, side, rad):
    r0, c0 = idx_to_rc(center, side)
    idxs = []
    for r in range(max(0, r0-rad), min(side, r0+rad+1)):
        for c in range(max(0, c0-rad), min(side, c0+rad+1)):
            idxs.append(rc_to_idx(r, c, side))
    return np.array(idxs, dtype=int)

def make_blob_truth(n, hot, rad, amp=1.0, mode="uniform"):
    side = int(np.sqrt(n))
    assert side * side == n
    idxs = neighborhood_indices(hot, side, rad)
    x = np.zeros(n, dtype=float)
    if mode == "uniform":
        x[idxs] = amp
    elif mode == "gaussian":
        # simple discrete gaussian on grid radius
        r0, c0 = idx_to_rc(hot, side)
        for i in idxs:
            r, c = idx_to_rc(i, side)
            d2 = (r-r0)**2 + (c-c0)**2
            x[i] = amp * np.exp(-0.5 * d2 / max(1e-12, (rad/1.5)**2))
        x[idxs] = x[idxs] / (np.max(x[idxs]) + 1e-12) * amp
    else:
        raise ValueError("mode must be uniform or gaussian")
    return x, idxs

def tikhonov_svd(J, dv, lam):
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    Ut_dv = U.T @ dv
    filt = s / (s**2 + lam**2)
    return Vt.T @ (filt * Ut_dv)

def make_dv(J, x_true, noise, seed=0):
    dv_clean = J @ x_true
    if noise <= 0:
        return dv_clean
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(J.shape[0])
    z = z / (np.linalg.norm(z) + 1e-12)
    return dv_clean + noise * np.linalg.norm(dv_clean) * z

def blob_metrics2(x, blob_idxs, hot, side):
    xp = np.maximum(x, 0)
    imax = int(np.argmax(xp))
    hr, hc = idx_to_rc(hot, side)
    mr, mc = idx_to_rc(imax, side)
    peak_err = abs(hr-mr) + abs(hc-mc)

    blob_sum = float(np.sum(xp[blob_idxs]))
    total_sum = float(np.sum(xp) + 1e-12)
    blob_energy_frac = blob_sum / total_sum

    # "dominance" of blob: blob_sum / max single value (bigger is better)
    blob_over_max = float(blob_sum / (np.max(xp) + 1e-12))

    # centroid of reconstruction (positive part)
    if total_sum > 0:
        idx = np.arange(xp.size)
        centroid = float(np.sum(idx * xp) / total_sum)
    else:
        centroid = float("nan")

    return peak_err, blob_energy_frac, blob_over_max, imax, centroid

def blob_metrics(x, blob_idxs, hot, side):
    xp = np.maximum(x, 0)
    imax = int(np.argmax(xp))

    # Peak distance to blob (0 if peak is inside blob)
    blob_set = set(int(i) for i in blob_idxs)
    if imax in blob_set:
        peak_dist_to_blob = 0
        argmax_in_blob = 1
    else:
        # compute Manhattan distance to nearest blob cell
        mr, mc = idx_to_rc(imax, side)
        dmin = 10**9
        for bi in blob_idxs:
            br, bc = idx_to_rc(int(bi), side)
            d = abs(mr-br) + abs(mc-bc)
            if d < dmin: dmin = d
        peak_dist_to_blob = int(dmin)
        argmax_in_blob = 0

    blob_sum = float(np.sum(xp[blob_idxs]))
    total_sum = float(np.sum(xp) + 1e-12)
    blob_energy_frac = blob_sum / total_sum

    blob_over_max = float(blob_sum / (np.max(xp) + 1e-12))

    if total_sum > 0:
        idx = np.arange(xp.size)
        centroid = float(np.sum(idx * xp) / total_sum)
    else:
        centroid = float("nan")

    return peak_dist_to_blob, argmax_in_blob, blob_energy_frac, blob_over_max, imax, centroid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--J", default="data/J_regions.npy")
    ap.add_argument("--hots", default="40,120,200")
    ap.add_argument("--noises", default="0.0,0.01,0.03")
    ap.add_argument("--rad", type=int, default=1, help="blob radius (1 => 3x3, 2 => 5x5)")
    ap.add_argument("--mode", default="uniform", choices=["uniform","gaussian"])
    ap.add_argument("--amp", type=float, default=1.0)
    ap.add_argument("--lam_min", type=float, default=1e-4)
    ap.add_argument("--lam_max", type=float, default=1e+0)
    ap.add_argument("--nlams", type=int, default=12)
    ap.add_argument("--out_csv", default="results/12_blob_robustness.csv")
    ap.add_argument("--save_example", action="store_true", help="save example truth/recon images for first case")
    ap.add_argument("--figdir", default="figures")
    args = ap.parse_args()

    ensure_dir(os.path.dirname(args.out_csv) or ".")
    ensure_dir(args.figdir)

    J = np.load(args.J)
    m, n = J.shape
    side = int(np.sqrt(n))
    assert side*side == n, "Expected n=256 (16x16)."

    hots = [int(x.strip()) for x in args.hots.split(",")]
    noises = [float(x.strip()) for x in args.noises.split(",")]
    lams = np.logspace(np.log10(args.lam_min), np.log10(args.lam_max), args.nlams)

    rows = []
    example_done = False

    for hot in hots:
        hot = int(np.clip(hot, 0, n-1))
        x_true, blob_idxs = make_blob_truth(n, hot, args.rad, amp=args.amp, mode=args.mode)

        for noise in noises:
            dv = make_dv(J, x_true, noise=noise, seed=0)

            best = None
            best_x = None

            for lam in lams:
                x = tikhonov_svd(J, dv, lam)
                # peak_err, blob_frac, blob_over_max, imax, centroid = blob_metrics(x, blob_idxs, hot, side)

                # Score: prefer energy inside blob and correct peak
                # score = (1.0 / (1.0 + peak_err)) * blob_frac * (0.5 + 0.5 * min(1.0, blob_over_max))
                peak_dist, in_blob, blob_frac, blob_over_max, imax, centroid = blob_metrics(x, blob_idxs, hot, side)
                score = (1.0 / (1.0 + peak_dist)) * blob_frac * (0.5 + 0.5 * min(1.0, blob_over_max))
                if (best is None) or (score > best["score"]):
                    # best = dict(
                    #     best_lambda=float(lam),
                    #     score=float(score),
                    #     peak_error=int(peak_err),
                    #     blob_energy_frac=float(blob_frac),
                    #     blob_over_max=float(blob_over_max),
                    #     argmax=int(imax),
                    #     centroid_index=float(centroid),
                    # )
                    best = dict(
                      best_lambda=float(lam),
                      score=float(score),
                      peak_dist_to_blob=int(peak_dist),
                      argmax_in_blob=int(in_blob),
                      blob_energy_frac=float(blob_frac),
                      blob_over_max=float(blob_over_max),
                      argmax=int(imax),
                      centroid_index=float(centroid),
                      )
                    best_x = x

            hr,hc = idx_to_rc(hot, side)
            mr,mc = idx_to_rc(best["argmax"], side)

            rows.append({
                "hot": hot, "hot_r": hr, "hot_c": hc,
                "noise": noise,
                "rad": args.rad,
                "mode": args.mode,
                "best_lambda": best["best_lambda"],
                "score": best["score"],
                # "peak_error_manhattan": best["peak_error"],
                "peak_dist_to_blob": best["peak_dist_to_blob"],
                "argmax_in_blob": best["argmax_in_blob"],
                "argmax": best["argmax"], "argmax_r": mr, "argmax_c": mc,
                "blob_energy_frac": best["blob_energy_frac"],
                "blob_over_max": best["blob_over_max"],
                "centroid_index": best["centroid_index"],
            })

            print(f"done: hot={hot} noise={noise:.3f} rad={args.rad} bestλ={best['best_lambda']:.3e} "
                  # f"err={best['peak_error']} blobFrac={best['blob_energy_frac']:.3f} blob/max={best['blob_over_max']:.3f}")
                  f"distToBlob={best['peak_dist_to_blob']} inBlob={best['argmax_in_blob']} blobFrac={best['blob_energy_frac']:.3f} blob/max={best['blob_over_max']:.3f}")

            # save one example figure if requested
            if args.save_example and (not example_done):
                plt.figure(figsize=(12,4))
                plt.subplot(1,3,1)
                plt.imshow(x_true.reshape(side,side), aspect="equal"); plt.title(f"Truth blob (hot={hot}, rad={args.rad})"); plt.colorbar(fraction=0.046, pad=0.04)
                plt.subplot(1,3,2)
                plt.imshow(best_x.reshape(side,side), aspect="equal"); plt.title(f"Best recon (λ={best['best_lambda']:.3e})"); plt.colorbar(fraction=0.046, pad=0.04)
                # mask view of blob region
                mask = np.zeros(n); mask[blob_idxs] = 1.0
                plt.subplot(1,3,3)
                plt.imshow(mask.reshape(side,side), aspect="equal"); plt.title("Blob support (mask)"); plt.colorbar(fraction=0.046, pad=0.04)
                plt.tight_layout()
                outp = os.path.join(args.figdir, "12_blob_example.png")
                plt.savefig(outp, dpi=200)
                plt.close()
                print(f"Saved example figure: {outp}")
                example_done = True

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved CSV  {args.out_csv}")

if __name__ == "__main__":
    main()
