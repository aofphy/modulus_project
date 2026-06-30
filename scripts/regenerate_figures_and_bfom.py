#!/usr/bin/env python3
"""
Regenerate Figs 5, 6, 7 and recompute BFoM table for PRMaterials manuscript.
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def featurize_magpie(df, formula_col="formula"):
    from matminer.featurizers.conversions import StrToComposition, CompositionToOxidComposition
    from matminer.featurizers.composition import ElementProperty
    from matminer.featurizers.composition.ion import OxidationStates

    stc = StrToComposition()
    stc.set_n_jobs(1)
    df = stc.featurize_dataframe(df, formula_col, ignore_errors=True)

    ep = ElementProperty.from_preset("magpie")
    ep.set_n_jobs(1)
    df = ep.featurize_dataframe(df, col_id="composition", ignore_errors=True)

    cto = CompositionToOxidComposition()
    cto.set_n_jobs(1)
    df = cto.featurize_dataframe(df, "composition", ignore_errors=True)

    os_feat = OxidationStates()
    os_feat.set_n_jobs(1)
    df = os_feat.featurize_dataframe(df, "composition_oxid", ignore_errors=True)

    return df, ep


def make_hap_features(element, ep_feat_obj, feature_cols, X_median):
    formula = 'Ca10P6O26H2' if element == 'Ca' else f'Ca9{element}1P6O26H2'
    temp_df = pd.DataFrame({'formula': [formula]})
    temp_df, _ = featurize_magpie(temp_df)
    result = pd.DataFrame(columns=feature_cols, dtype=float)
    for col in feature_cols:
        if col in temp_df.columns:
            result.loc[0, col] = temp_df[col].values[0]
        else:
            result.loc[0, col] = X_median[col]
    return result.astype(float)


def predict_property(element, feature_cols, model, scaler):
    from matminer.featurizers.conversions import StrToComposition
    from matminer.featurizers.composition import ElementProperty

    formula = 'Ca10P6O26H2' if element == 'Ca' else f'Ca9{element}1P6O26H2'
    temp_df = pd.DataFrame({'formula': [formula]})

    stc = StrToComposition()
    stc.set_n_jobs(1)
    temp_df = stc.featurize_dataframe(temp_df, "formula", ignore_errors=True)

    ep = ElementProperty.from_preset("magpie")
    ep.set_n_jobs(1)
    temp_df = ep.featurize_dataframe(temp_df, col_id="composition", ignore_errors=True)

    X_pred = temp_df[feature_cols].copy()
    X_pred = X_pred.fillna(0).replace([np.inf, -np.inf], 0)
    X_scaled = scaler.transform(X_pred)
    return model.predict(X_scaled)[0]


def main():
    from matminer.datasets.convenience_loaders import load_elastic_tensor
    from matminer.datasets import load_dataset
    from matminer.featurizers.composition import ElementProperty
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr
    import shap

    PROJECT = '/Users/aof_mac/Desktop/modulus_peoject'
    FIGURES_DIR = os.path.join(PROJECT, 'PRMaterials_Final_Submission', 'figures')
    os.makedirs(FIGURES_DIR, exist_ok=True)
    STYLE = os.path.join(PROJECT, 'physrev.mplstyle')

    if os.path.exists(STYLE):
        plt.style.use(STYLE)
    matplotlib.rcParams['text.usetex'] = False
    matplotlib.rcParams['mathtext.fontset'] = 'stix'
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['figure.dpi'] = 150
    matplotlib.rcParams['savefig.dpi'] = 300

    screening_csv = os.path.join(PROJECT, 'PRMaterials_Final_Submission',
                                 'supplemental', 'periodic_table_screening_results.csv')
    df_screen = pd.read_csv(screening_csv)
    df_screen.columns = [c.strip() for c in df_screen.columns]
    K_HAp = df_screen.loc[df_screen['Element'] == 'Ca', 'K (GPa)'].values[0]
    print(f"Pure HAp K_ML = {K_HAp:.2f} GPa")

    dft_data = {
        'Pure': {'E_s': 0.00, 'Eg': 5.25, 'K_DFT': 80.0},
        'Na':   {'E_s': 1.79, 'Eg': 4.84, 'K_DFT': None},
        'Mg':   {'E_s': 0.45, 'Eg': 5.02, 'K_DFT': 80.0},
        'Sr':   {'E_s': 0.28, 'Eg': 5.15, 'K_DFT': 79.7},
        'Sc':   {'E_s': 2.30, 'Eg': 0.20, 'K_DFT': 74.4},
        'Ti':   {'E_s': 11.42, 'Eg': 5.20, 'K_DFT': 75.4},
        'Fe':   {'E_s': 6.24, 'Eg': 0.13, 'K_DFT': 77.2},
        'Cu':   {'E_s': 7.04, 'Eg': 0.79, 'K_DFT': None},
        'Zn':   {'E_s': 3.18, 'Eg': 4.63, 'K_DFT': 81.1},
        'Al':   {'E_s': 1.52, 'Eg': 4.95, 'K_DFT': 68.5},
        'Ga':   {'E_s': 4.21, 'Eg': 4.12, 'K_DFT': None},
        'La':   {'E_s': 1.88, 'Eg': 4.61, 'K_DFT': 70.3},
        'Ce':   {'E_s': 2.15, 'Eg': 3.82, 'K_DFT': None},
        'Cr':   {'E_s': None, 'Eg': None, 'K_DFT': 71.7},
        'Zr':   {'E_s': None, 'Eg': None, 'K_DFT': 68.7},
    }

    # =================================================================
    # STEP 1: Train composition-only RF + SHAP → Fig 5
    # =================================================================
    print("\n" + "="*70)
    print("STEP 1: Training composition-only RF model + SHAP analysis")
    print("="*70)

    print("Loading AFLOW elastic tensor dataset...")
    df = load_elastic_tensor()

    print("Featurizing with MAGPIE composition-only features...")
    df, ep_feat = featurize_magpie(df, "formula")

    y = df['K_VRH'].values
    excluded = ["G_VRH", "K_VRH", "elastic_anisotropy", "formula", "material_id",
                "poisson_ratio", "structure", "composition", "composition_oxid",
                "volume", "nsites", "compliance_tensor", "elastic_tensor",
                "elastic_tensor_original", "K_Voigt", "G_Voigt", "K_Reuss", "G_Reuss",
                "density", "vpa", "packing fraction"]
    X = df.drop([c for c in excluded if c in df.columns], axis=1, errors='ignore')
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(X.median()).replace([np.inf, -np.inf], np.nan).fillna(X.median())

    feature_names = X.columns.tolist()
    print(f"  Features: {len(feature_names)} (composition-only)")
    print(f"  Samples: {len(y)}")

    rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    print(f"  Train R²: {rf.score(X, y):.4f}")

    X_median = X.median()

    representative_dopants = ['Ca', 'Mg', 'Sr', 'Ti', 'Zr', 'Cr', 'Sc', 'Fe',
                              'Zn', 'Al', 'La', 'Lu', 'Y', 'Ga', 'Na', 'K']
    X_hap_list = []
    valid_dopants = []
    for elem in representative_dopants:
        try:
            row = make_hap_features(elem, ep_feat, feature_names, X_median)
            X_hap_list.append(row)
            valid_dopants.append(elem)
        except Exception as e:
            print(f"  Skip {elem}: {e}")

    X_hap = pd.concat(X_hap_list, ignore_index=True).astype(float)
    print(f"  SHAP analysis on {len(valid_dopants)} HAp compositions...")

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_hap)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:12]
    top_features = [feature_names[i] for i in top_idx]
    top_shap = shap_values[:, top_idx]
    print(f"  Top 3 features: {top_features[:3]}")

    # --- Fig 5 ---
    print("\nGenerating Fig 5: SHAP heatmap...")
    fig5, ax5 = plt.subplots(figsize=(10, 6))

    def short_name(f):
        return (f.replace('MagpieData ', '').replace('mean ', 'μ ')
                 .replace('std_dev ', 'σ ').replace('range ', 'Δ ')
                 .replace('minimum ', 'min ').replace('maximum ', 'max ')
                 .replace('mode ', 'mode '))

    short_labels = [short_name(f) for f in top_features]
    vbound = np.percentile(np.abs(top_shap), 95)
    im = ax5.imshow(top_shap, cmap='RdBu_r', aspect='auto', vmin=-vbound, vmax=vbound)
    ax5.set_xticks(range(len(short_labels)))
    ax5.set_xticklabels(short_labels, rotation=45, ha='right', fontsize=9)
    ax5.set_yticks(range(len(valid_dopants)))
    ax5.set_yticklabels([f'{d}-HAp' for d in valid_dopants], fontsize=9)
    ax5.set_xlabel('Feature')
    ax5.set_ylabel('Dopant Composition')
    plt.colorbar(im, ax=ax5, label='SHAP value (GPa)')
    plt.tight_layout()

    fig5_path = os.path.join(FIGURES_DIR, 'Fig5_shap_heatmap.png')
    fig5.savefig(fig5_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig5.savefig(fig5_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig5)
    print(f"  Saved: {fig5_path}")

    # =================================================================
    # STEP 2: Train E_form and E_g models (MatBench)
    # =================================================================
    print("\n" + "="*70)
    print("STEP 2: Training formation energy model (MatBench)")
    print("="*70)

    print("Loading MatBench formation energy dataset...")
    df_ef = load_dataset("matbench_mp_e_form")
    print(f"  Loaded {len(df_ef)} samples")

    df_ef_sample = df_ef.sample(n=10000, random_state=42).copy()
    df_ef_sample['formula'] = df_ef_sample['structure'].apply(lambda x: x.composition.reduced_formula)

    print("Featurizing formation energy data...")
    from matminer.featurizers.conversions import StrToComposition
    stc_ef = StrToComposition()
    stc_ef.set_n_jobs(1)
    df_ef_sample = stc_ef.featurize_dataframe(df_ef_sample, "formula", ignore_errors=True)

    ep_ef = ElementProperty.from_preset("magpie")
    ep_ef.set_n_jobs(1)
    df_ef_sample = ep_ef.featurize_dataframe(df_ef_sample, col_id="composition", ignore_errors=True)

    ef_features = ep_ef.feature_labels()
    X_ef = df_ef_sample[ef_features].copy()
    y_ef = df_ef_sample['e_form'].values
    X_ef = X_ef.fillna(X_ef.median()).replace([np.inf, -np.inf], np.nan).fillna(X_ef.median())
    valid = ~(X_ef.isna().any(axis=1) | np.isnan(y_ef))
    X_ef, y_ef = X_ef[valid], y_ef[valid]

    scaler_ef = StandardScaler()
    X_ef_scaled = scaler_ef.fit_transform(X_ef)
    rf_ef = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf_ef.fit(X_ef_scaled, y_ef)
    print(f"  E_form model train R²: {rf_ef.score(X_ef_scaled, y_ef):.4f}")

    print("\nLoading MatBench band gap dataset...")
    df_bg = load_dataset("matbench_mp_gap")
    df_bg_sample = df_bg.sample(n=10000, random_state=42).copy()
    df_bg_sample['formula'] = df_bg_sample['structure'].apply(lambda x: x.composition.reduced_formula)

    stc_bg = StrToComposition()
    stc_bg.set_n_jobs(1)
    df_bg_sample = stc_bg.featurize_dataframe(df_bg_sample, "formula", ignore_errors=True)

    ep_bg = ElementProperty.from_preset("magpie")
    ep_bg.set_n_jobs(1)
    df_bg_sample = ep_bg.featurize_dataframe(df_bg_sample, col_id="composition", ignore_errors=True)

    bg_features = ep_bg.feature_labels()
    X_bg = df_bg_sample[bg_features].copy()
    y_bg = df_bg_sample['gap pbe'].values
    X_bg = X_bg.fillna(X_bg.median()).replace([np.inf, -np.inf], np.nan).fillna(X_bg.median())
    valid_bg = ~(X_bg.isna().any(axis=1) | np.isnan(y_bg))
    X_bg, y_bg = X_bg[valid_bg], y_bg[valid_bg]

    scaler_bg = StandardScaler()
    X_bg_scaled = scaler_bg.fit_transform(X_bg)
    rf_bg = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf_bg.fit(X_bg_scaled, y_bg)
    print(f"  E_g model train R²: {rf_bg.score(X_bg_scaled, y_bg):.4f}")

    # =================================================================
    # STEP 3: Predict E_form/E_g for all 59 elements → BFoM
    # =================================================================
    print("\n" + "="*70)
    print("STEP 3: Predicting E_form and E_g for all elements, recomputing BFoM")
    print("="*70)

    elements = df_screen['Element'].tolist()
    eform_preds, eg_preds = {}, {}
    for elem in elements:
        try:
            eform_preds[elem] = predict_property(elem, ef_features, rf_ef, scaler_ef)
            eg_preds[elem] = predict_property(elem, bg_features, rf_bg, scaler_bg)
        except Exception as e:
            print(f"  Warning: {elem} failed: {e}")
            eform_preds[elem] = np.nan
            eg_preds[elem] = np.nan

    E_form_0 = eform_preds.get('Ca', -2.5)
    E_g_0 = eg_preds.get('Ca', 3.2)
    print(f"  E_form(pure HAp) = {E_form_0:.3f} eV/atom")
    print(f"  E_g(pure HAp) = {E_g_0:.3f} eV")

    tox_map = {'Low': 1.0, 'Moderate': 0.5, 'High': 0.1}

    bfom_results = []
    for _, row in df_screen.iterrows():
        elem = row['Element']
        K = row['K (GPa)']
        tox = row['Toxicity']
        T_f = tox_map.get(tox, 0.5)
        E_form = eform_preds.get(elem, np.nan)
        E_g = eg_preds.get(elem, np.nan)

        if np.isnan(E_form) or np.isnan(E_g):
            bfom = np.nan
        else:
            dE_form = abs(E_form - E_form_0)
            dE_g = abs(E_g - E_g_0)
            eg_term = max(0, 1 - dE_g / (2 * abs(E_g_0)))
            bfom = (K / K_HAp) / (1 + dE_form) * eg_term * T_f

        bfom_results.append({
            'Element': elem, 'K_GPa': K, 'E_form': E_form,
            'dE_form': abs(E_form - E_form_0) if not np.isnan(E_form) else np.nan,
            'E_g': E_g, 'T_f': T_f, 'BFoM': bfom,
        })

    df_bfom = pd.DataFrame(bfom_results).dropna(subset=['BFoM'])
    df_bfom = df_bfom.sort_values('BFoM', ascending=False).reset_index(drop=True)
    df_bfom['Rank'] = range(1, len(df_bfom) + 1)

    print("\nTop 15 by BFoM (using ML-predicted E_form):")
    print(f"{'Rank':<5} {'Elem':<6} {'K(GPa)':<9} {'|dE_form|':<11} {'E_g(eV)':<9} {'T_f':<5} {'BFoM':<8}")
    print("-" * 55)
    for _, r in df_bfom.head(15).iterrows():
        print(f"{r['Rank']:<5.0f} {r['Element']:<6} {r['K_GPa']:<9.2f} {r['dE_form']:<11.3f} "
              f"{r['E_g']:<9.3f} {r['T_f']:<5.1f} {r['BFoM']:<8.3f}")

    bfom_tex_path = os.path.join(PROJECT, 'PRMaterials_Final_Submission', 'manuscript', 'bfom_table_recomputed.tex')
    with open(bfom_tex_path, 'w') as f:
        f.write("% BFoM recomputed using ML-predicted E_form (Eq. 4)\n")
        f.write("\\begin{tabular}{clccccc}\n\\hline\\hline\n")
        f.write("Rank & Elem. & $K$ (GPa) & $|E_\\text{form} - E_\\text{form}^0|$ & "
                "$E_g$ (eV) & $T_f$ & BFoM \\\\\n\\hline\n")
        for _, r in df_bfom.head(15).iterrows():
            f.write(f"{int(r['Rank'])} & {r['Element']} & {r['K_GPa']:.2f} & "
                    f"{r['dE_form']:.2f} & {r['E_g']:.2f} & {r['T_f']:.1f} & "
                    f"{r['BFoM']:.3f} \\\\\n")
        f.write("\\hline\\hline\n\\end{tabular}\n")
    print(f"\nBFoM LaTeX saved: {bfom_tex_path}")

    df_bfom.to_csv(bfom_tex_path.replace('.tex', '.csv'), index=False)

    # =================================================================
    # STEP 4: Co-doping table
    # =================================================================
    print("\n" + "="*70)
    print("STEP 4: Recomputing co-doping table with ML-predicted E_form")
    print("="*70)

    codoping_pairs = [
        ('Sr', 'Mg', 'Stability + strength'),
        ('Sr', 'Zn', 'Stability + antibacterial'),
        ('Sr', 'Y',  'Stability + luminescence'),
        ('Mg', 'Zn', 'Strength + antibacterial'),
        ('Sr', 'Fe', 'Stability + magnetic'),
    ]

    codoping_results = []
    for a, b, role in codoping_pairs:
        K_a = df_screen.loc[df_screen['Element'] == a, 'K (GPa)'].values[0]
        K_b = df_screen.loc[df_screen['Element'] == b, 'K (GPa)'].values[0]
        K_mix = (K_a + K_b) / 2
        E_form_mix = (eform_preds.get(a, E_form_0) + eform_preds.get(b, E_form_0)) / 2
        dE_form_mix = abs(E_form_mix - E_form_0)
        Eg_mix = (eg_preds.get(a, E_g_0) + eg_preds.get(b, E_g_0)) / 2
        T_f_a = tox_map.get(df_screen.loc[df_screen['Element'] == a, 'Toxicity'].values[0], 0.5)
        T_f_b = tox_map.get(df_screen.loc[df_screen['Element'] == b, 'Toxicity'].values[0], 0.5)
        T_f_mix = min(T_f_a, T_f_b)
        eg_term = max(0, 1 - abs(Eg_mix - E_g_0) / (2 * abs(E_g_0)))
        bfom_mix = (K_mix / K_HAp) / (1 + dE_form_mix) * eg_term * T_f_mix

        label = f"{a}-{b}"
        print(f"  {label:<10} K={K_mix:.2f}  |dE_form|={dE_form_mix:.3f}  BFoM={bfom_mix:.3f}  {role}")
        codoping_results.append({
            'System': label, 'K_GPa': K_mix, 'dE_form': dE_form_mix,
            'BFoM': bfom_mix, 'Role': role
        })

    codop_tex = os.path.join(PROJECT, 'PRMaterials_Final_Submission', 'manuscript', 'codoping_table_recomputed.tex')
    with open(codop_tex, 'w') as f:
        f.write("% Co-doping predictions recomputed with ML-predicted E_form\n")
        f.write("\\begin{tabular}{lcccc}\n\\hline\\hline\n")
        f.write("System & $K$ (GPa) & $|\\Delta E_\\text{form}|$ & BFoM & Functional role \\\\\n\\hline\n")
        for r in codoping_results:
            f.write(f"{r['System']} & {r['K_GPa']:.2f} & {r['dE_form']:.2f} & "
                    f"{r['BFoM']:.3f} & {r['Role']} \\\\\n")
        f.write("\\hline\\hline\n\\end{tabular}\n")
    print(f"  Co-doping LaTeX saved: {codop_tex}")

    # =================================================================
    # FIG 6: Pareto trade-off (correct K values)
    # =================================================================
    print("\n" + "="*70)
    print("STEP 5: Generating Fig 6 (Pareto trade-off)")
    print("="*70)

    pareto_elements = ['Sr', 'Mg', 'Zn', 'Al', 'La', 'Ti', 'Sc', 'Fe', 'Ga', 'Na', 'Ce', 'Cu']
    pareto_data = []
    for elem in pareto_elements:
        if elem in dft_data and dft_data[elem]['E_s'] is not None:
            K_ml = df_screen.loc[df_screen['Element'] == elem, 'K (GPa)'].values
            if len(K_ml) > 0:
                pareto_data.append({
                    'Element': elem, 'K_ML': K_ml[0], 'E_s': dft_data[elem]['E_s'],
                    'Toxicity': df_screen.loc[df_screen['Element'] == elem, 'Toxicity'].values[0],
                })

    df_pareto = pd.DataFrame(pareto_data)

    fig6, ax6 = plt.subplots(figsize=(8, 6))
    tox_colors = {'Low': '#2ca02c', 'Moderate': '#ff7f0e', 'High': '#d62728'}
    for tox, color in tox_colors.items():
        mask = df_pareto['Toxicity'] == tox
        if mask.sum() > 0:
            ax6.scatter(df_pareto.loc[mask, 'E_s'], df_pareto.loc[mask, 'K_ML'],
                        c=color, s=120, edgecolors='black', linewidth=0.8,
                        label=f'{tox} toxicity', alpha=0.85, zorder=3)

    for _, row in df_pareto.iterrows():
        offset = (5, 5)
        if row['Element'] in ['Ti', 'Sc']:
            offset = (5, -12)
        elif row['Element'] == 'Fe':
            offset = (-15, 8)
        ax6.annotate(row['Element'], (row['E_s'], row['K_ML']),
                     xytext=offset, textcoords='offset points', fontsize=9, fontweight='bold')

    ax6.axhspan(K_HAp, df_pareto['K_ML'].max() + 2, alpha=0.08, color='green', zorder=0)
    ax6.axhline(y=K_HAp, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                label=f'Pure HAp ({K_HAp:.1f} GPa)')
    ax6.set_xlabel('DFT Substitution Energy $E_s$ (eV)', fontsize=12)
    ax6.set_ylabel('ML-Predicted Bulk Modulus (GPa)', fontsize=12)
    ax6.legend(loc='upper right', fontsize=9)
    plt.tight_layout()

    fig6_path = os.path.join(FIGURES_DIR, 'Fig6_pareto_tradeoff.png')
    fig6.savefig(fig6_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig6.savefig(fig6_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig6)
    print(f"  Saved: {fig6_path}")

    # =================================================================
    # FIG 7: Concentration dependence (correct baseline)
    # =================================================================
    print("\n" + "="*70)
    print("STEP 6: Generating Fig 7 (concentration dependence)")
    print("="*70)

    def predict_K_at_concentration(dopant, x):
        if x == 0:
            formula = 'Ca10P6O26H2'
        elif x == 10:
            formula = f'{dopant}10P6O26H2'
        else:
            formula = f'Ca{10-x}{dopant}{x}P6O26H2'

        temp_df = pd.DataFrame({'formula': [formula]})
        temp_df, _ = featurize_magpie(temp_df)

        X_pred = pd.DataFrame(columns=feature_names, dtype=float)
        for col in feature_names:
            if col in temp_df.columns:
                X_pred.loc[0, col] = temp_df[col].values[0]
            else:
                X_pred.loc[0, col] = X_median[col]
        return rf.predict(X_pred.astype(float))[0]

    x_values = np.arange(0, 11, 1)
    K_sr, K_mg = [], []
    for x in x_values:
        try:
            K_sr.append(predict_K_at_concentration('Sr', x))
        except:
            K_sr.append(np.nan)
        try:
            K_mg.append(predict_K_at_concentration('Mg', x))
        except:
            K_mg.append(np.nan)

    mol_pct = (x_values / 10) * 100
    print(f"  Pure HAp baseline (x=0): {K_sr[0]:.2f} GPa")
    print(f"  Sr at 10%: {K_sr[1]:.2f} GPa")
    print(f"  Mg at 10%: {K_mg[1]:.2f} GPa")

    fig7, ax7 = plt.subplots(figsize=(8, 5))
    ax7.plot(mol_pct, K_sr, 'o-', color='#2E86AB', linewidth=2, markersize=7, label='Sr doping')
    ax7.plot(mol_pct, K_mg, 's-', color='#A23B72', linewidth=2, markersize=7, label='Mg doping')
    ax7.axhline(y=K_sr[0], color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                label=f'Pure HAp ({K_sr[0]:.1f} GPa)')
    ax7.axvspan(30, 100, alpha=0.08, color='gray', zorder=0)
    ax7.text(65, max(K_sr + K_mg) - 1, 'Extrapolation\nregion', fontsize=9,
             ha='center', va='top', color='gray', fontstyle='italic')
    ax7.set_xlabel('Dopant Concentration (mol%)', fontsize=12)
    ax7.set_ylabel('Predicted Bulk Modulus (GPa)', fontsize=12)
    ax7.legend(loc='best', fontsize=10)
    ax7.set_xlim(-5, 105)
    plt.tight_layout()

    fig7_path = os.path.join(FIGURES_DIR, 'Fig7_concentration_dependence.png')
    fig7.savefig(fig7_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig7.savefig(fig7_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig7)
    print(f"  Saved: {fig7_path}")

    # =================================================================
    # STEP 7: Spearman rho
    # =================================================================
    print("\n" + "="*70)
    print("STEP 7: Spearman rank correlation (K_ML vs K_DFT)")
    print("="*70)

    elastic_data = [
        ('Pure', 102.9, 80.0), ('Mg', 102.8, 80.0), ('Sr', 104.1, 79.7),
        ('Ti', 106.9, 75.4), ('Sc', 104.7, 74.4), ('Fe', 103.1, 77.2),
        ('Zn', 101.3, 81.1), ('Al', 102.6, 68.5), ('La', 103.6, 70.3),
        ('Cr', 106.2, 71.7), ('Zr', 106.6, 68.7),
    ]

    K_ml_list = [e[1] for e in elastic_data]
    K_dft_list = [e[2] for e in elastic_data]
    rho_all, p_all = spearmanr(K_ml_list, K_dft_list)
    print(f"\nAll 11 systems: rho = {rho_all:.4f}, p = {p_all:.4f}")

    isovalent = [(n, m, d) for n, m, d in elastic_data if n in ['Pure', 'Mg', 'Sr', 'Zn']]
    aliovalent = [(n, m, d) for n, m, d in elastic_data if n not in ['Pure', 'Mg', 'Sr', 'Zn']]

    if len(isovalent) >= 3:
        rho_iso, p_iso = spearmanr([e[1] for e in isovalent], [e[2] for e in isovalent])
        print(f"Isovalent ({len(isovalent)}): rho = {rho_iso:.4f}, p = {p_iso:.4f}")
        print(f"  K_DFT range: {min(e[2] for e in isovalent):.1f} - {max(e[2] for e in isovalent):.1f} GPa")

    if len(aliovalent) >= 3:
        rho_ali, p_ali = spearmanr([e[1] for e in aliovalent], [e[2] for e in aliovalent])
        print(f"Aliovalent ({len(aliovalent)}): rho = {rho_ali:.4f}, p = {p_ali:.4f}")

    deltas = np.array(K_dft_list) - np.array(K_ml_list)
    print(f"\nSystematic offset: {np.mean(deltas):.1f} +/- {np.std(deltas):.1f} GPa")
    print(f"  Isovalent: {np.mean([e[2]-e[1] for e in isovalent]):.1f} +/- {np.std([e[2]-e[1] for e in isovalent]):.1f} GPa")
    print(f"  Aliovalent: {np.mean([e[2]-e[1] for e in aliovalent]):.1f} +/- {np.std([e[2]-e[1] for e in aliovalent]):.1f} GPa")

    print("\n" + "="*70)
    print("ALL DONE")
    print("="*70)
    print(f"\nOutputs:")
    print(f"  Fig 5: {os.path.join(FIGURES_DIR, 'Fig5_shap_heatmap.png')}")
    print(f"  Fig 6: {os.path.join(FIGURES_DIR, 'Fig6_pareto_tradeoff.png')}")
    print(f"  Fig 7: {os.path.join(FIGURES_DIR, 'Fig7_concentration_dependence.png')}")
    print(f"  BFoM table: {bfom_tex_path}")
    print(f"  Co-doping table: {codop_tex}")


if __name__ == '__main__':
    main()
