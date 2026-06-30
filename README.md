# modulus_project — Cross-domain ML screening of cationic dopants in hydroxyapatite

Data and analysis code accompanying the paper:

> **Machine-learning screening of cationic dopants in hydroxyapatite: Cross-domain
> predictions from large-scale databases validated by density functional theory**,
> *Physical Review Materials* (submitted).

Random Forest models trained on AFLOW and MatBench are applied to 59 non-radioactive
elements substituted at the Ca²⁺ site of HAp (Ca₁₀(PO₄)₆(OH)₂), predicting bulk modulus,
band gap, and formation energy, with DFT validation including elastic tensor calculations.

**Interactive database:** https://aofphy.github.io/-hap-dopant-database

## Contents

```
data/
  periodic_table_screening_results.csv   ML-predicted properties for all 59 dopants
  elastic_results.csv                    DFT (VASP) elastic-tensor results for 11 compositions
  comprehensive_analysis_results.json    aggregated screening/analysis metrics
  integrated_HAp_design_results.csv      multi-objective (BFoM) ranking
scripts/
  regenerate_figures_and_bfom.py         reproduce manuscript figures and the BFoM ranking
  extract_elastic.py                     parse VASP output into elastic constants / moduli
```

## Reproducing

```bash
pip install scikit-learn matminer pandas numpy matplotlib seaborn shap
python scripts/regenerate_figures_and_bfom.py
```

Training data are obtained from the public [AFLOW](http://aflowlib.org) and
[MatBench](https://matbench.materialsproject.org) databases via their APIs.

## Citation

Please cite the paper above if you use this data or code.
