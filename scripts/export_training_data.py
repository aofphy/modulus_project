"""Export the training sets, feature matrices and trained models used in the paper.

Mirrors scripts/regenerate_figures_and_bfom.py (Steps 1-2) exactly:
  K   : matminer elastic_tensor_2015, all 1,181 compounds, RF(200 trees, depth 15)
  E_f : matbench_mp_e_form, 10,000-row sample (seed 42), StandardScaler + RF(100, depth 15)
  E_g : matbench_mp_gap,    10,000-row sample (seed 42), StandardScaler + RF(100, depth 15)

Outputs
  data/training/*.csv           formula + target (raw training sets)
  data/features/*.csv.gz        feature matrix actually fed to each model (+ target)
  models/*.joblib               fitted models (scikit-learn version in models/VERSIONS.txt)

    python scripts/export_training_data.py
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
import matminer
from matminer.datasets import load_dataset
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.conversions import StrToComposition
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from regenerate_figures_and_bfom import featurize_magpie  # same featurizer as the paper

ROOT = os.path.join(os.path.dirname(__file__), '..')
N_SAMPLE, SEED = 10000, 42
EXCLUDED = ["G_VRH", "K_VRH", "elastic_anisotropy", "formula", "material_id",
            "poisson_ratio", "structure", "composition", "composition_oxid",
            "volume", "nsites", "compliance_tensor", "elastic_tensor",
            "elastic_tensor_original", "K_Voigt", "G_Voigt", "K_Reuss", "G_Reuss",
            "density", "vpa", "packing fraction"]


def out(*p):
    path = os.path.join(ROOT, *p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def bulk_modulus():
    df = load_dataset('elastic_tensor_2015')
    cols = ['material_id', 'formula', 'nsites', 'space_group', 'volume',
            'K_VRH', 'K_Voigt', 'K_Reuss', 'G_VRH', 'G_Voigt', 'G_Reuss',
            'elastic_anisotropy', 'poisson_ratio']
    df[cols].to_csv(out('data', 'training', 'elastic_tensor_2015.csv'), index=False)

    df, _ = featurize_magpie(df, 'formula')
    y = df['K_VRH'].values
    X = df.drop([c for c in EXCLUDED if c in df.columns], axis=1)
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(X.median()).replace([np.inf, -np.inf], np.nan).fillna(X.median())

    X.assign(material_id=df['material_id'].values, formula=df['formula'].values, K_VRH=y) \
     .to_csv(out('data', 'features', 'bulk_modulus_features.csv.gz'), index=False)
    rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1).fit(X, y)
    joblib.dump(rf, out('models', 'rf_bulk_modulus.joblib'), compress=3)
    print(f'K   : {X.shape[0]} samples x {X.shape[1]} features, train R2 {rf.score(X, y):.4f}')


def matbench(name, target, tag):
    df = load_dataset(name)
    s = df.sample(n=N_SAMPLE, random_state=SEED).copy()
    # ponytail: run_bootstrap_n1000.py's 5,000-row sample is the first 5,000 rows of this one
    assert s.index[:5000].equals(df.sample(n=5000, random_state=SEED).index)
    s['formula'] = s['structure'].apply(lambda x: x.composition.reduced_formula)
    s['matbench_index'] = s.index
    s[['matbench_index', 'formula', target]].to_csv(
        out('data', 'training', f'{name}_sample{N_SAMPLE}_seed{SEED}.csv'), index=False)

    s = StrToComposition().featurize_dataframe(s, 'formula', ignore_errors=True)
    ep = ElementProperty.from_preset('magpie')
    s = ep.featurize_dataframe(s, col_id='composition', ignore_errors=True)
    X = s[ep.feature_labels()].copy()
    y = s[target].values
    X = X.fillna(X.median()).replace([np.inf, -np.inf], np.nan).fillna(X.median())
    valid = ~(X.isna().any(axis=1) | np.isnan(y))
    X, y, s = X[valid], y[valid], s[valid]

    X.assign(matbench_index=s['matbench_index'].values, formula=s['formula'].values, **{target: y}) \
     .to_csv(out('data', 'features', f'{tag}_features.csv.gz'), index=False)
    model = make_pipeline(StandardScaler(),
                          RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)).fit(X, y)
    joblib.dump(model, out('models', f'rf_{tag}.joblib'), compress=3)
    print(f'{tag}: {X.shape[0]} samples x {X.shape[1]} features, train R2 {model.score(X, y):.4f}')


def main():
    bulk_modulus()
    matbench('matbench_mp_e_form', 'e_form', 'formation_energy')
    matbench('matbench_mp_gap', 'gap pbe', 'band_gap')
    with open(out('models', 'VERSIONS.txt'), 'w') as f:
        f.write(f'python {sys.version.split()[0]}\nscikit-learn {sklearn.__version__}\n'
                f'matminer {matminer.__version__}\njoblib {joblib.__version__}\n')


if __name__ == '__main__':
    main()
