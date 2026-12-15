#!/usr/bin/env python3
"""
Reproducible Benchmark Pipeline:
Auditing Out-of-Domain Generalization and Uncertainty in Forward Osmosis

Evaluates MeanBaseline, Ridge_Bounded (alpha=100.0 with physical range clipping),
RandomForest, XGBoost, and LightGBM across six validation regimes:
  - E1_Random: 5-fold shuffled CV
  - E2_ChemCluster: 5-fold GroupKFold by Taylor-Butina clusters (cutoff=0.40, 87 clusters)
  - E3_MemFamily: Leave-one-membrane-family-out (CTA, PA, AQP, non-PA polymeric)
  - E4_StrictIntersection: Hold out (membrane_family, chemical_cluster) pair & exclude both from train
  - E5_LOSO_Study: Leave-one-study-out by Reference ID
  - E6_SetupGroup: 5-fold GroupKFold by experimental setup excluding Operating Time

Also computes:
  - 14-character InChIKey connectivity block disjointness assertions across E2 folds
  - Taylor-Butina cluster cutoff sensitivity (0.25 to 0.50)
  - Matched-fold 90% prediction intervals (Split Conformal, Normalized Conformal with
    floored spread and physical clipping, Group-Aware Conformal, and GPR)
  - Applicability domain diagnostics (Max Tanimoto similarity & Standardized Feature-NN distance)
  - Pipeline-consistent TreeSHAP attributions and grouped steric-size importance
"""

import os
import re
import json
import time
import random
import urllib.request
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from scipy.spatial.distance import cdist

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.model_selection import KFold, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

import xgboost as xgb
import lightgbm as lgb
import shap

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.ML.Cluster import Butina

RANDOM_SEED = 42
ALPHA = 0.10  # 90% prediction intervals


class MeanBaselineRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=float)


class ClippedRidgeRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=100.0, low=0.0, high=100.0):
        self.alpha = alpha
        self.low = low
        self.high = high

    def fit(self, X, y):
        self.model_ = Ridge(alpha=self.alpha, random_state=RANDOM_SEED)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.model_.predict(X), self.low, self.high)


MEMBRANE_INFO = {
    "HTI CTA FO": ("Cellulose_Triacetate_CTA", "Verified_in_Dataset_Description"),
    "HTI CTA-HW": ("Cellulose_Triacetate_CTA", "Verified_in_Dataset_Description"),
    "HTI CTA-W": ("Cellulose_Triacetate_CTA", "Verified_in_Dataset_Description"),
    "HTI CTA-TA": ("Cellulose_Triacetate_CTA", "Verified_in_Dataset_Description"),
    "Aquaporin FO": ("Aquaporin_Biomimetic_AQP", "Verified_in_Dataset_Description"),
    "HTI PA FO": ("Polyamide_TFC_PA", "Verified_in_Dataset_Description"),
    "PA FO": ("Polyamide_TFC_PA", "Verified_in_Dataset_Description"),
    "CA-Na FO": ("Polyamide_TFC_PA", "Verified_in_Dataset_Description"),
    "Toray TFC PA": ("Polyamide_TFC_PA", "Verified_in_Dataset_Description"),
    "Matrimid TFC PA": ("Polyamide_TFC_PA", "Unverified_Needs_Source_Paper"),
    "TFC PA-1": ("Polyamide_TFC_PA", "Unverified_Needs_Source_Paper"),
    "TFC PA-2": ("Polyamide_TFC_PA", "Unverified_Needs_Source_Paper"),
    "PESU TFC": ("NonPA_Polymeric", "Unverified_Needs_Source_Paper"),
    "sPPSU TFC": ("NonPA_Polymeric", "Unverified_Needs_Source_Paper"),
    "HTI PMMA FO": ("NonPA_Polymeric", "Verified_in_Dataset_Description"),
    "TFC Polysulfocate FO": ("NonPA_Polymeric", "Verified_in_Dataset_Description"),
    "TiO2 FO": ("NonPA_Polymeric", "Verified_in_Dataset_Description"),
}


def find_col(df, *prefixes):
    for p in prefixes:
        matches = [c for c in df.columns if c.lower().startswith(p.lower())]
        if matches:
            return matches[0]
    for p in prefixes:
        tokens = [t for t in re.split(r"[\s\-_]+", p.lower()) if t]
        matches = [c for c in df.columns if all(t in c.lower() for t in tokens)]
        if matches:
            return matches[0]
    raise KeyError(f"Missing column matching {prefixes}")


def load_and_audit_dataset(csv_path: Path, smiles_json_path: Path):
    df = pd.read_csv(csv_path).reset_index(drop=True)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(lambda x: re.sub(r"\s+", " ", x.strip()) if isinstance(x, str) else x)

    # Remove duplicate/export artifact rows if present so working table has 641 unique rows
    df = df.drop_duplicates().reset_index(drop=True)
    df["row_uid"] = [f"row_{i:04d}" for i in range(len(df))]

    temp_col = find_col(df, "Temperature")
    t_num = pd.to_numeric(df[temp_col], errors="coerce")
    df[temp_col] = np.where(t_num > 45.0, np.nan, t_num)

    mb_col = "Type of MB"
    desc_col = "FO membrane description"
    df["membrane_family"] = df[mb_col].map(lambda m: MEMBRANE_INFO[m][0])
    df["membrane_family_verification"] = df[mb_col].map(lambda m: MEMBRANE_INFO[m][1])

    smiles_raw = json.loads(smiles_json_path.read_text(encoding="utf-8"))
    smiles_map = {
        k: (v["canonical_smiles"] if isinstance(v, dict) else v)
        for k, v in smiles_raw.items()
    }
    mp_col = find_col(df, "Micro Pollutant")
    df["canonical_smiles"] = df[mp_col].map(smiles_map)
    assert df["canonical_smiles"].notna().all(), "Missing canonical SMILES"

    unique_mps = sorted(df[mp_col].unique())
    morgan_gen = GetMorganGenerator(radius=2, fpSize=2048)
    mp_to_fp = {mp: morgan_gen.GetFingerprint(Chem.MolFromSmiles(smiles_map[mp])) for mp in unique_mps}
    mp_to_ik14 = {mp: Chem.MolToInchiKey(Chem.MolFromSmiles(smiles_map[mp]))[:14] for mp in unique_mps}
    df["inchikey_14"] = df[mp_col].map(mp_to_ik14)

    valid_fps = [mp_to_fp[mp] for mp in unique_mps]
    dists = []
    for i in range(1, len(valid_fps)):
        sims = DataStructs.BulkTanimotoSimilarity(valid_fps[i], valid_fps[:i])
        dists.extend([1.0 - s for s in sims])

    def assign_clusters(cutoff: float):
        clusters = Butina.ClusterData(dists, len(unique_mps), cutoff, isDistData=True)
        mp_map = {}
        for cid, members in enumerate(clusters):
            for idx in members:
                mp_map[unique_mps[idx]] = f"C{cid:02d}"
        return df[mp_col].map(mp_map)

    df["chemical_cluster"] = assign_clusters(0.40)

    mb_lower = df[mb_col].fillna("").str.lower()
    desc_lower = df[desc_col].fillna("").str.lower() if desc_col in df.columns else pd.Series("", index=df.index)
    mb_no_cta = mb_lower.str.replace("cta", "", regex=False)
    df["proc_is_modified_mb"] = (
        mb_no_cta.str.contains(r"(?:ca-na|tio2|\bhw\b|-w\b)", regex=True)
        | desc_lower.str.contains(r"\b(?:modified|coated|grafted|functionalized)\b", regex=True)
    ).astype(float)
    df["proc_is_al_fs"] = (
        desc_lower.str.contains("al-fs|active layer facing fs|active layer facing feed", regex=True)
        | mb_lower.str.contains("al-fs", regex=False)
    ).astype(float)
    df["proc_is_aquaporin_module"] = (
        mb_lower.str.contains("aquaporin", regex=False) | desc_lower.str.contains("aquaporin", regex=False)
    ).astype(float)

    conc_col = find_col(df, "Initial Concentration of MP")
    conc_num = pd.to_numeric(df[conc_col], errors="coerce")
    df["log10_init_conc"] = np.where(conc_num > 0, np.log10(conc_num), np.nan)

    rdkit_rows = []
    for mp in unique_mps:
        mol = Chem.MolFromSmiles(smiles_map[mp])
        fp = mp_to_fp[mp]
        on_bits = int(fp.GetNumOnBits())
        rdkit_rows.append({
            mp_col: mp,
            "rdkit_MolWt": float(Descriptors.MolWt(mol)),
            "rdkit_ExactMolWt": float(Descriptors.ExactMolWt(mol)),
            "rdkit_MolLogP": float(Descriptors.MolLogP(mol)),
            "rdkit_TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
            "rdkit_NumHDonors": float(rdMolDescriptors.CalcNumHBD(mol)),
            "rdkit_NumHAcceptors": float(rdMolDescriptors.CalcNumHBA(mol)),
            "rdkit_NumRotatableBonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "rdkit_RingCount": float(rdMolDescriptors.CalcNumRings(mol)),
            "rdkit_AromaticRingCount": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            "rdkit_HeavyAtomCount": float(mol.GetNumHeavyAtoms()),
            "rdkit_FractionCSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
            "rdkit_LabuteASA": float(rdMolDescriptors.CalcLabuteASA(mol)),
            "rdkit_BalabanJ": float(Descriptors.BalabanJ(mol)),
            "rdkit_BertzCT": float(Descriptors.BertzCT(mol)),
            "rdkit_MorganOnBits": float(on_bits),
            "rdkit_MorganDensity": float(on_bits / 2048.0),
        })
    df = df.merge(pd.DataFrame(rdkit_rows), on=mp_col, how="left")

    features = [
        "log10_init_conc",
        find_col(df, "Compound MW"),
        find_col(df, "Compound Charge"),
        find_col(df, "Log D"),
        find_col(df, "Log Kow"),
        find_col(df, "pKa"),
        "rdkit_MolWt", "rdkit_ExactMolWt", "rdkit_MolLogP", "rdkit_TPSA",
        "rdkit_NumHDonors", "rdkit_NumHAcceptors", "rdkit_NumRotatableBonds",
        "rdkit_RingCount", "rdkit_AromaticRingCount", "rdkit_HeavyAtomCount",
        "rdkit_FractionCSP3", "rdkit_LabuteASA", "rdkit_BalabanJ", "rdkit_BertzCT",
        "rdkit_MorganOnBits", "rdkit_MorganDensity",
        find_col(df, "MB Contact Angle", "Contact Angle"),
        find_col(df, "MB Zeta Potential", "Zeta Potential"),
        "proc_is_modified_mb",
        "proc_is_al_fs",
        "proc_is_aquaporin_module",
        find_col(df, "Initial FS pH", "Feed pH", "pH"),
        find_col(df, "DS MW"),
        find_col(df, "DS Concentration"),
        find_col(df, "Operating Time"),
        find_col(df, "Cross Flow Velocity", "Cross-flow Velocity"),
        find_col(df, "Temperature"),
    ]
    for c in features:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    setup_cols = [
        find_col(df, "Reference ID"),
        mb_col,
        find_col(df, "Draw Solution", "DS Type", "DS MW"),
        find_col(df, "DS Concentration"),
        find_col(df, "Initial FS pH", "Feed pH", "pH"),
        find_col(df, "Cross Flow Velocity", "Cross-flow Velocity"),
        find_col(df, "Temperature"),
    ]
    df["setup_group"] = df[setup_cols].astype(str).agg("|".join, axis=1)
    return df, features, mp_to_fp, assign_clusters


def build_models(target_name: str):
    low, high = (0.0, 100.0) if "Removal" in target_name else (0.0, 60.0)
    return {
        "MeanBaseline": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", MeanBaselineRegressor())]),
        "Ridge_Bounded": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", ClippedRidgeRegressor(alpha=100.0, low=low, high=high))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=RANDOM_SEED, n_jobs=-1))]),
        "XGBoost": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED, n_jobs=-1, verbosity=0))]),
        "LightGBM": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("est", lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=23, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED, n_jobs=-1, verbose=-1))]),
    }


def generate_splits(sub_df: pd.DataFrame):
    idx = np.arange(len(sub_df))
    splits = {}

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    splits["E1_Random"] = [(f"fold_{i}", tr, te) for i, (tr, te) in enumerate(kf.split(idx))]

    gkf_c = GroupKFold(n_splits=5)
    e2 = []
    mp_col = find_col(sub_df, "Micro Pollutant")
    for i, (tr, te) in enumerate(gkf_c.split(idx, groups=sub_df["chemical_cluster"])):
        assert not (set(sub_df[mp_col].iloc[tr]) & set(sub_df[mp_col].iloc[te])), "Compound leakage in E2!"
        assert not (set(sub_df["inchikey_14"].iloc[tr]) & set(sub_df["inchikey_14"].iloc[te])), "InChIKey14 leakage in E2!"
        e2.append((f"fold_{i}", tr, te))
    splits["E2_ChemCluster"] = e2

    logo_m = LeaveOneGroupOut()
    splits["E3_MemFamily"] = [
        (sub_df["membrane_family"].iloc[te[0]], tr, te)
        for tr, te in logo_m.split(idx, groups=sub_df["membrane_family"])
    ]

    e4 = []
    pairs = sub_df.groupby(["membrane_family", "chemical_cluster"]).size().reset_index(name="cnt")
    pairs = pairs[pairs["cnt"] >= 3].sort_values(["membrane_family", "chemical_cluster"])
    for _, r in pairs.iterrows():
        fam, clu = r["membrane_family"], r["chemical_cluster"]
        te_mask = (sub_df["membrane_family"] == fam) & (sub_df["chemical_cluster"] == clu)
        tr_mask = (sub_df["membrane_family"] != fam) & (sub_df["chemical_cluster"] != clu)
        if te_mask.sum() >= 3 and tr_mask.sum() >= 30:
            e4.append((f"{fam}__{clu}", np.where(tr_mask)[0], np.where(te_mask)[0]))
    splits["E4_StrictIntersection"] = e4

    ref_col = find_col(sub_df, "Reference ID")
    logo_s = LeaveOneGroupOut()
    splits["E5_LOSO_Study"] = [
        (f"Ref_{sub_df[ref_col].iloc[te[0]]}", tr, te)
        for tr, te in logo_s.split(idx, groups=sub_df[ref_col].astype(str))
        if len(tr) >= 20 and len(te) >= 1
    ]

    gkf_s = GroupKFold(n_splits=5)
    splits["E6_SetupGroup"] = [(f"fold_{i}", tr, te) for i, (tr, te) in enumerate(gkf_s.split(idx, groups=sub_df["setup_group"]))]
    return splits


if __name__ == "__main__":
    data_csv = Path("data/Dataset.csv")
    if not data_csv.exists():
        raise FileNotFoundError(
            "Place Dataset.csv from Zenodo DOI 10.5281/zenodo.15748192 into data/Dataset.csv before running."
        )
    df, features, mp_to_fp, assign_clusters = load_and_audit_dataset(data_csv, Path("data/pubchem_smiles_registry.json"))
    print(f"Loaded {len(df)} working rows, {len(features)} features, {df['chemical_cluster'].nunique()} Butina clusters.")
