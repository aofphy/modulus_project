#!/usr/bin/env python3
"""
Extract elastic constants from VASP OUTCAR and compute Voigt-Reuss-Hill bulk modulus.

Usage:
    python extract_elastic.py              # Run from elastic_calculations/
    python extract_elastic.py /path/to/dir # Specify base directory

Output:
    - Prints summary table to stdout
    - Writes elastic_results.csv
    - Writes LaTeX table for manuscript (elastic_results.tex)
"""

import os
import sys
import re
import csv
import numpy as np

# --- Configuration ---
DIRS = [
    ("00_Pure",        "Pure", "---"),
    ("01_Mg",          "Mg",   "Ca1"),
    ("02_Sr",          "Sr",   "Ca1"),
    ("03_Ti",          "Ti",   "Ca2"),
    ("04_Sc",          "Sc",   "Ca2"),
    ("05_Fe",          "Fe",   "Ca2"),
    ("06_Zn",          "Zn",   "Ca1"),
    ("07_Al",          "Al",   "Ca1"),
    ("08_La",          "La",   "Ca1"),
    ("09_Cr",          "Cr",   "Ca2"),
    ("10_Zr/2_elastic", "Zr",  "Ca2"),
]

# ML-predicted bulk moduli from screening CSV (GPa)
K_ML = {
    "Pure": 102.918,
    "Mg":   102.786,
    "Sr":   104.095,
    "Ti":   106.880,
    "Sc":   104.743,
    "Fe":   103.085,
    "Zn":   101.309,
    "Al":   102.572,
    "La":   103.609,
    "Cr":   106.221,
    "Zr":   106.585,
}


def parse_elastic_tensor(outcar_path):
    """Parse the 6x6 elastic tensor (in kBar) from VASP OUTCAR."""
    if not os.path.exists(outcar_path):
        return None

    with open(outcar_path, "r") as f:
        lines = f.readlines()

    # Find "TOTAL ELASTIC MODULI (kBar)" block
    tensor = None
    for i, line in enumerate(lines):
        if "TOTAL ELASTIC MODULI (kBar)" in line:
            # Skip header lines: "Direction  XX  YY  ZZ  XY  YZ  ZX"
            # Then 6 lines of data
            tensor = np.zeros((6, 6))
            for j in range(6):
                data_line = lines[i + 3 + j].split()
                # First token is label (XX, YY, etc.), rest are values
                values = [float(x) for x in data_line[1:7]]
                tensor[j, :] = values
            break

    if tensor is None:
        return None

    # Convert kBar to GPa (1 kBar = 0.1 GPa)
    tensor_gpa = tensor * 0.1
    return tensor_gpa


def voigt_bulk_modulus(C):
    """Voigt upper bound for bulk modulus from elastic tensor C (GPa)."""
    K_V = (1.0 / 9.0) * (C[0, 0] + C[1, 1] + C[2, 2]
                          + 2 * (C[0, 1] + C[0, 2] + C[1, 2]))
    return K_V


def reuss_bulk_modulus(C):
    """Reuss lower bound for bulk modulus from elastic tensor C (GPa)."""
    S = np.linalg.inv(C)
    K_R = 1.0 / (S[0, 0] + S[1, 1] + S[2, 2]
                  + 2 * (S[0, 1] + S[0, 2] + S[1, 2]))
    return K_R


def vrh_bulk_modulus(C):
    """Voigt-Reuss-Hill average bulk modulus."""
    K_V = voigt_bulk_modulus(C)
    K_R = reuss_bulk_modulus(C)
    K_VRH = 0.5 * (K_V + K_R)
    return K_VRH, K_V, K_R


def voigt_shear_modulus(C):
    """Voigt upper bound for shear modulus."""
    G_V = (1.0 / 15.0) * (C[0, 0] + C[1, 1] + C[2, 2]
                           - C[0, 1] - C[0, 2] - C[1, 2]
                           + 3 * (C[3, 3] + C[4, 4] + C[5, 5]))
    return G_V


def reuss_shear_modulus(C):
    """Reuss lower bound for shear modulus."""
    S = np.linalg.inv(C)
    G_R = 15.0 / (4 * (S[0, 0] + S[1, 1] + S[2, 2])
                   - 4 * (S[0, 1] + S[0, 2] + S[1, 2])
                   + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    return G_R


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))

    results = []
    print("=" * 85)
    print(f"{'Dopant':<8} {'Site':<5} {'K_DFT':>8} {'K_ML':>8} {'ΔK':>8} "
          f"{'K_Voigt':>8} {'K_Reuss':>8} {'G_VRH':>8} {'Status'}")
    print(f"{'':8} {'':5} {'(GPa)':>8} {'(GPa)':>8} {'(GPa)':>8} "
          f"{'(GPa)':>8} {'(GPa)':>8} {'(GPa)':>8}")
    print("-" * 85)

    for dirname, dopant, site in DIRS:
        outcar = os.path.join(base, dirname, "OUTCAR")
        C = parse_elastic_tensor(outcar)

        if C is None:
            print(f"{dopant:<8} {site:<5} {'---':>8} {K_ML[dopant]:>8.2f} "
                  f"{'---':>8} {'---':>8} {'---':>8} {'---':>8} NOT FOUND")
            results.append({
                "Dopant": dopant, "Site": site,
                "K_DFT": None, "K_ML": K_ML[dopant], "DeltaK": None,
                "K_Voigt": None, "K_Reuss": None, "G_VRH": None,
                "Status": "NOT FOUND"
            })
            continue

        try:
            K_VRH, K_V, K_R = vrh_bulk_modulus(C)
            G_V = voigt_shear_modulus(C)
            G_R = reuss_shear_modulus(C)
            G_VRH = 0.5 * (G_V + G_R)
            delta = K_VRH - K_ML[dopant]
            status = "OK"

            # Sanity checks
            if K_VRH < 0 or K_VRH > 500:
                status = "SUSPECT"
            if K_V < K_R:
                status = "BOUNDS_ERR"

            print(f"{dopant:<8} {site:<5} {K_VRH:>8.2f} {K_ML[dopant]:>8.2f} "
                  f"{delta:>+8.2f} {K_V:>8.2f} {K_R:>8.2f} {G_VRH:>8.2f} {status}")

            results.append({
                "Dopant": dopant, "Site": site,
                "K_DFT": round(K_VRH, 2), "K_ML": round(K_ML[dopant], 2),
                "DeltaK": round(delta, 2),
                "K_Voigt": round(K_V, 2), "K_Reuss": round(K_R, 2),
                "G_VRH": round(G_VRH, 2), "Status": status
            })
        except Exception as e:
            print(f"{dopant:<8} {site:<5} {'ERR':>8} {K_ML[dopant]:>8.2f} "
                  f"{'---':>8} {'---':>8} {'---':>8} {'---':>8} ERROR: {e}")
            results.append({
                "Dopant": dopant, "Site": site,
                "K_DFT": None, "K_ML": K_ML[dopant], "DeltaK": None,
                "K_Voigt": None, "K_Reuss": None, "G_VRH": None,
                "Status": f"ERROR: {e}"
            })

    print("=" * 85)

    # --- Compute summary statistics ---
    valid = [r for r in results if r["K_DFT"] is not None and r["Status"] == "OK"]
    if valid:
        deltas = [r["DeltaK"] for r in valid]
        mae = np.mean(np.abs(deltas))
        mean_offset = np.mean(deltas)
        print(f"\nSummary ({len(valid)} systems):")
        print(f"  Mean absolute error (MAE):  {mae:.2f} GPa")
        print(f"  Mean signed offset:         {mean_offset:+.2f} GPa")
        print(f"  Max |ΔK|:                   {max(np.abs(deltas)):.2f} GPa")

        # Rank correlation
        dft_ranks = np.argsort([r["K_DFT"] for r in valid])
        ml_ranks = np.argsort([r["K_ML"] for r in valid])
        from scipy.stats import spearmanr
        try:
            rho, pval = spearmanr(
                [r["K_DFT"] for r in valid],
                [r["K_ML"] for r in valid]
            )
            print(f"  Spearman rank correlation:  ρ = {rho:.3f} (p = {pval:.4f})")
        except ImportError:
            print("  (Install scipy for rank correlation)")

    # --- Write CSV ---
    csv_path = os.path.join(base, "elastic_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "Dopant", "Site", "K_DFT", "K_ML", "DeltaK",
            "K_Voigt", "K_Reuss", "G_VRH", "Status"
        ])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nCSV written to: {csv_path}")

    # --- Write LaTeX table for manuscript ---
    tex_path = os.path.join(base, "elastic_results.tex")
    with open(tex_path, "w") as f:
        f.write("% Auto-generated LaTeX table - paste into manuscript Table V\n")
        f.write("% Replace [val] placeholders in PRMaterials_Manuscript.tex\n\n")
        for r in results:
            if r["K_DFT"] is not None:
                f.write(f"{r['Dopant']} & {r['K_ML']:.1f} & "
                        f"{r['K_DFT']:.1f} & {r['DeltaK']:+.1f} \\\\\n")
            else:
                f.write(f"% {r['Dopant']} -- NO DATA\n")
    print(f"LaTeX written to: {tex_path}")


if __name__ == "__main__":
    main()
