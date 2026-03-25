#!/usr/bin/env python3
import argparse, csv, os
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/10_robustness.csv")
    ap.add_argument("--figdir", default="figures")
    args = ap.parse_args()

    ensure_dir(args.figdir)

    rows = []
    with open(args.csv, "r") as f:
        for r in csv.DictReader(f):
            rows.append({
                "hot": int(r["hot"]),
                "noise": float(r["noise"]),
                "best_lambda": float(r["best_lambda"]),
                "err": int(r["peak_error_manhattan"]),
                "tom": float(r["true_over_max"]),
                "nb": float(r["nb_energy_frac(rad=1)"]),
            })

    hots = sorted(set(r["hot"] for r in rows))
    noises = sorted(set(r["noise"] for r in rows))

    # Plot 1: peak error vs noise
    plt.figure()
    for h in hots:
        xs = []
        ys = []
        for n in noises:
            rr = [r for r in rows if r["hot"] == h and abs(r["noise"]-n) < 1e-12][0]
            xs.append(n); ys.append(rr["err"])
        plt.plot(xs, ys, marker="o", label=f"hot={h}")
    plt.xlabel("noise level")
    plt.ylabel("peak location error (Manhattan)")
    plt.title("Peak error vs noise")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "11_peak_error_vs_noise.png"), dpi=200)
    plt.close()

    # Plot 2: best lambda vs noise (log y)
    plt.figure()
    for h in hots:
        xs = []
        ys = []
        for n in noises:
            rr = [r for r in rows if r["hot"] == h and abs(r["noise"]-n) < 1e-12][0]
            xs.append(n); ys.append(rr["best_lambda"])
        plt.semilogy(xs, ys, marker="o", label=f"hot={h}")
    plt.xlabel("noise level")
    plt.ylabel("best λ (log scale)")
    plt.title("Best λ vs noise")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "11_best_lambda_vs_noise.png"), dpi=200)
    plt.close()

    # Optional Plot 3: true_over_max vs noise
    plt.figure()
    for h in hots:
        xs = []
        ys = []
        for n in noises:
            rr = [r for r in rows if r["hot"] == h and abs(r["noise"]-n) < 1e-12][0]
            xs.append(n); ys.append(rr["tom"])
        plt.plot(xs, ys, marker="o", label=f"hot={h}")
    plt.xlabel("noise level")
    plt.ylabel("true_over_max")
    plt.title("Dominance (true_over_max) vs noise")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.figdir, "11_true_over_max_vs_noise.png"), dpi=200)
    plt.close()

    print(" 11 plots saved ")
    print(" - figures/11_peak_error_vs_noise.png")
    print(" - figures/11_best_lambda_vs_noise.png")
    print(" - figures/11_true_over_max_vs_noise.png")

if __name__ == "__main__":
    main()
