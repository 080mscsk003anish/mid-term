#!/usr/bin/env python3
import argparse, numpy as np

def idx_to_rc(i, side): return i//side, i%side
def rc_to_idx(r,c,side): return r*side+c

def neighborhood(i, side, rad=1):
    r,c = idx_to_rc(i, side)
    out=[]
    for rr in range(max(0,r-rad), min(side,r+rad+1)):
        for cc in range(max(0,c-rad), min(side,c+rad+1)):
            out.append(rc_to_idx(rr,cc,side))
    return np.array(out, dtype=int)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True, help="recon npy file")
    ap.add_argument("--hot", type=int, required=True)
    ap.add_argument("--rad", type=int, default=1)
    args = ap.parse_args()

    x = np.load(args.x).reshape(-1)
    n = x.size
    side = int(np.sqrt(n))
    hot = int(np.clip(args.hot, 0, n-1))

    xp = np.maximum(x, 0)
    imax = int(np.argmax(xp))

    hr,hc = idx_to_rc(hot, side)
    mr,mc = idx_to_rc(imax, side)
    manhattan = abs(hr-mr) + abs(hc-mc)

    true_over_max = float(xp[hot] / (np.max(xp) + 1e-12))

    nb = neighborhood(hot, side, rad=args.rad)
    nb_frac = float(np.sum(xp[nb]) / (np.sum(xp) + 1e-12))

    print("Metrics ✅")
    print(f"hot={hot} (r={hr},c={hc})  argmax={imax} (r={mr},c={mc})")
    print(f"peak_location_error(manhattan) = {manhattan}")
    print(f"true_over_max = {true_over_max:.4f}")
    print(f"neighborhood_energy_frac(rad={args.rad}) = {nb_frac:.4f}")

if __name__ == '__main__':
    main()
