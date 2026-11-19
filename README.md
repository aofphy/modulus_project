# modulus_project: ML screening of cationic dopants in hydroxyapatite

Data, trained models and analysis code for:

> N. Pandech, L. Ngamwongwan, S. Jungthawan, W. Sailuam, I. Fongkaew,
> **Machine-learning screening of cationic dopants in hydroxyapatite: Cross-domain
> predictions from large-scale databases validated by density functional theory**,
> *Materials Today Communications* (2026) 116613.
> https://doi.org/10.1016/j.mtcomm.2026.116613

Random Forest models trained on large DFT databases predict the bulk modulus, band gap
and formation energy of 58 cationic dopants at the Ca site of HAp (Ca₉M(PO₄)₆(OH)₂, 10 mol%).
A DFT tier (58 relaxed 44-atom structures, 15 elastic tensors) tests the predictions.

**Interactive database:** https://aofphy.github.io/-hap-dopant-database

## Contents

```
data/
  training/                                  raw training sets (formula + target)
    elastic_tensor_2015.csv                  1,181 compounds, K_VRH / G_VRH etc.  -> bulk modulus model
    matbench_mp_gap_sample10000_seed42.csv   10,000 of 106,113 PBE band gaps      -> band gap model
    matbench_mp_e_form_sample10000_seed42.csv 10,000 of 132,752 formation energies -> formation energy model
  features/                                  feature matrices fed to each model (+ target column)
    bulk_modulus_features.csv.gz             1,181 x 138 (see note below)
    band_gap_features.csv.gz                 10,000 x 132 Magpie
    formation_energy_features.csv.gz         10,000 x 132 Magpie
  periodic_table_screening_results.csv       ML predictions for the 58 dopants + pure HAp (Fig. 2, Table 3)
  dft_relaxed_structures_44atom.csv          58 relaxed structures, 29 dopants x Ca1/Ca2 (Supp. Table S8)
  elastic_results.csv                        15 DFT elastic tensors: Table 6, Supp. Table S6, Supp. S11
  comprehensive_analysis_results.json        aggregated screening/analysis metrics
  integrated_HAp_design_results.csv          multi-objective (BFoM) ranking
models/
  rf_bulk_modulus.joblib                     RandomForest, 200 trees, max_depth 15
  rf_band_gap.joblib                         StandardScaler + RandomForest, 100 trees, max_depth 15
  rf_formation_energy.joblib                 StandardScaler + RandomForest, 100 trees, max_depth 15
  VERSIONS.txt                               library versions the models were saved with
scripts/
  export_training_data.py                    rebuild data/training, data/features and models/
  regenerate_figures_and_bfom.py             reproduce manuscript figures and the BFoM ranking
  extract_elastic.py                         parse VASP output into elastic constants / moduli
```

## Training data

| Model | Source (matminer dataset) | Reference | n |
|---|---|---|---|
| Bulk modulus K_VRH | `elastic_tensor_2015` | de Jong et al., *Sci. Data* 2, 150009 (2015) | 1,181 |
| Band gap (PBE) | `matbench_mp_gap`, `df.sample(n=10000, random_state=42)` | Dunn et al., *npj Comput. Mater.* 6, 138 (2020) | 10,000 |
| Formation energy | `matbench_mp_e_form`, `df.sample(n=10000, random_state=42)` | Dunn et al., *npj Comput. Mater.* 6, 138 (2020) | 10,000 |

`matbench_index` is the row index in the original MatBench dataframe, so every sampled
entry can be traced back to its source structure. The 5,000-row samples used for the
bootstrap runs are the first 5,000 rows of these files (same seed).

Features are Matminer Magpie composition descriptors (132) computed from `formula`.
Missing values are filled with the column median.

Note on the bulk modulus model: as implemented in `regenerate_figures_and_bfom.py`, it
uses 138 inputs: the 132 Magpie descriptors, 4 oxidation-state statistics (min, max,
range, std_dev), and the two numeric columns `space_group` and `kpoint_density` carried
over from the dataset. For the HAp compositions the last two are not defined and are set
to the training-set median. The band gap and formation energy models use the 132 Magpie
descriptors only.

## Using the trained models

```python
import joblib, pandas as pd
X = pd.read_csv('data/features/bulk_modulus_features.csv.gz')
model = joblib.load('models/rf_bulk_modulus.joblib')
pred = model.predict(X[model.feature_names_in_])
```

joblib files are tied to the scikit-learn version in `models/VERSIONS.txt`. With a
different version, rebuild them with `python scripts/export_training_data.py`
(downloads the datasets through matminer on first run).

## Reproducing

```bash
pip install scikit-learn matminer pandas numpy matplotlib seaborn shap joblib
python scripts/export_training_data.py      # training sets, feature matrices, models
python scripts/regenerate_figures_and_bfom.py
```

## Citation

Please cite the paper above if you use this data or code.
