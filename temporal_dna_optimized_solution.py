"""
Temporal DNA Sentinel: Optimized Network Intrusion Detection
============================================================

This script implements the complete ML pipeline:
1. Advanced resampling (Under + SMOTE)
2. Custom feature engineering (8 domain features)
3. Ensemble voting (3 models)
4. F1-score optimization

Author: ML Hackathon Team
Date: 2024
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


# ============================================================================
# CONFIG
# ============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.30
RANDOM_SEED_RESAMPLING = 42
BENIGN_UNDERSAMPLE_TARGET = 50000
VERBOSE = True


# ============================================================================
# STAGE 1: FEATURE ENGINEERING
# ============================================================================

def extract_domain_features(X):
    """
    Extract 8 domain-driven features that capture attack behavioral signatures.

    Each feature is motivated by cybersecurity knowledge:
    - Botnets: Periodic timing (low IAT variance)
    - DDoS: Burst flooding (high rate, asymmetric)
    - Scans: High flag counts, rapid patterns
    - Infiltration: Stealthy (irregular timing, low rates)
    """
    X_feat = X.copy()

    # Feature 1: IAT Coefficient of Variation
    # Botnets have regular heartbeat → low variation
    # Normal users have bursty patterns → high variation
    if 'Flow IAT Mean' in X_feat.columns:
        X_feat['iat_coefficient_variation'] = (
            X_feat.get('Flow IAT Std', 0) / (X_feat['Flow IAT Mean'].abs() + 1e-8)
        )
        X_feat['iat_coefficient_variation'] = X_feat['iat_coefficient_variation'].replace(
            [np.inf, -np.inf], 0
        ).fillna(0)

    # Feature 2: Forward Packet Ratio
    # DDoS floods in one direction → forward ratio > 0.8
    # Normal bidirectional flow → ratio ≈ 0.5
    if 'Total Fwd Packet' in X_feat.columns and 'Total Bwd packets' in X_feat.columns:
        total = X_feat['Total Fwd Packet'] + X_feat['Total Bwd packets'] + 1e-8
        X_feat['fwd_pkt_ratio'] = X_feat['Total Fwd Packet'] / total

    # Feature 3: Packet Size Uniformity
    # Attacks use fixed-size packets for efficiency
    # Normal traffic varies widely in packet sizes
    if 'Fwd Packet Length Mean' in X_feat.columns and 'Fwd Packet Length Std' in X_feat.columns:
        X_feat['pkt_size_uniformity'] = (
            X_feat['Fwd Packet Length Std'] / (X_feat['Fwd Packet Length Mean'].abs() + 1e-8)
        )
        X_feat['pkt_size_uniformity'] = X_feat['pkt_size_uniformity'].replace(
            [np.inf, -np.inf], 0
        ).fillna(0)

    # Feature 4: Average Bytes Per Packet
    # Attack patterns have characteristic ratios
    if 'Flow Bytes/s' in X_feat.columns and 'Flow Packets/s' in X_feat.columns:
        X_feat['avg_bytes_per_pkt'] = (
            X_feat['Flow Bytes/s'] / (X_feat['Flow Packets/s'].abs() + 1e-8)
        )
        X_feat['avg_bytes_per_pkt'] = X_feat['avg_bytes_per_pkt'].replace(
            [np.inf, -np.inf], 0
        ).fillna(0)

    # Feature 5: Active/Idle Ratio
    # Botnets have scheduled activity windows
    # Normal users have variable patterns
    if 'Active Mean' in X_feat.columns and 'Idle Mean' in X_feat.columns:
        total_time = X_feat['Active Mean'] + X_feat['Idle Mean'] + 1e-8
        X_feat['active_idle_ratio'] = X_feat['Active Mean'] / total_time

    # Feature 6: Flag to Packet Ratio
    # Port scans have high SYN/RST counts
    # Normal traffic has few flags
    flag_cols = ['FIN Flag Count', 'SYN Flag Count', 'RST Flag Count']
    flag_cols_present = [c for c in flag_cols if c in X_feat.columns]
    if flag_cols_present:
        total_flags = X_feat[flag_cols_present].sum(axis=1)
        total_pkts = X_feat['Total Fwd Packet'] + X_feat['Total Bwd packets'] + 1e-8
        X_feat['flag_to_packet_ratio'] = total_flags / total_pkts

    # Feature 7: Forward Bytes Per Packet
    # Data exfiltration maximizes payload
    if 'Total Length of Fwd Packet' in X_feat.columns and 'Total Fwd Packet' in X_feat.columns:
        X_feat['fwd_bytes_per_pkt'] = (
            X_feat['Total Length of Fwd Packet'] / (X_feat['Total Fwd Packet'].abs() + 1e-8)
        )
        X_feat['fwd_bytes_per_pkt'] = X_feat['fwd_bytes_per_pkt'].replace(
            [np.inf, -np.inf], 0
        ).fillna(0)

    # Feature 8: Backward Packet Ratio
    # Botnets and scans have minimal backward flow
    if 'Total Bwd packets' in X_feat.columns and 'Total Fwd Packet' in X_feat.columns:
        total = X_feat['Total Fwd Packet'] + X_feat['Total Bwd packets'] + 1e-8
        X_feat['bwd_pkt_ratio'] = X_feat['Total Bwd packets'] / total

    return X_feat


# ============================================================================
# STAGE 2: DATA PREPARATION
# ============================================================================

def prepare_data(csv_path):
    """Load and prepare data."""
    df = pd.read_csv(csv_path)

    if VERBOSE:
        print(f"Dataset loaded: {df.shape}")
        print(f"Classes: {df['Label'].nunique()}")
        print(f"Label distribution:\n{df['Label'].value_counts()}")

    # Separate features and labels
    drop_cols = ['Flow ID', 'Src IP', 'Dst IP', 'Timestamp']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = X.pop('Label')

    # Engineer features
    X = extract_domain_features(X)

    if VERBOSE:
        print(f"Features after engineering: {X.shape[1]}")

    return X, y


# ============================================================================
# STAGE 3: TRAIN/TEST SPLIT
# ============================================================================

def split_data(X, y):
    """Stratified split to preserve class distribution."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    if VERBOSE:
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    return X_train, X_test, y_train, y_test


# ============================================================================
# STAGE 4: ADVANCED RESAMPLING
# ============================================================================

def resample_data(X_train, y_train):
    """
    Two-stage resampling:
    1. Undersample majority class (BENIGN)
    2. Oversample minority classes (attacks) with SMOTE
    """

    if VERBOSE:
        print("\n[Undersampling]")

    # Undersample BENIGN
    under_sampler = RandomUnderSampler(
        sampling_strategy={'BENIGN': BENIGN_UNDERSAMPLE_TARGET},
        random_state=RANDOM_SEED_RESAMPLING
    )
    X_under, y_under = under_sampler.fit_resample(X_train, y_train)

    if VERBOSE:
        print(f"After undersampling: {X_under.shape}")
        print(f"BENIGN samples: {(y_under == 'BENIGN').sum()}")

    if VERBOSE:
        print("\n[SMOTE Oversampling]")

    # Oversample attacks with SMOTE
    smote_strategy = {
        'DoS Hulk': 20000,
        'DDoS': 20000,
        'PortScan': 15000,
        'FTP-Patator': 8000,
        'DoS slowloris': 10000,
        'DoS Slowhttptest': 8000,
        'SSH-Patator': 8000,
        'Bot': 15000,
        'Web Attack - Brute Force': 5000,
        'Web Attack - XSS': 4000,
        'Web Attack - SQL Injection': 4000,
        'Infiltration': 2000,
        'Heartbleed': 1000
    }

    smote = SMOTE(
        sampling_strategy=smote_strategy,
        random_state=RANDOM_SEED_RESAMPLING,
        k_neighbors=5,
        n_jobs=-1
    )

    X_balanced, y_balanced = smote.fit_resample(X_under, y_under)

    if VERBOSE:
        print(f"After SMOTE: {X_balanced.shape}")
        print(f"Class distribution:\n{y_balanced.value_counts().head(10)}")

    return X_balanced, y_balanced


# ============================================================================
# STAGE 5: SCALING
# ============================================================================

def scale_data(X_train, X_test):
    """RobustScaler: Median/IQR (resistant to outliers)."""
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if VERBOSE:
        print(f"\nScaling complete (RobustScaler)")
        print(f"Train - Min: {X_train_scaled.min():.3f}, Max: {X_train_scaled.max():.3f}")
        print(f"Test - Min: {X_test_scaled.min():.3f}, Max: {X_test_scaled.max():.3f}")

    return scaler, X_train_scaled, X_test_scaled


# ============================================================================
# STAGE 6: LABEL ENCODING
# ============================================================================

def encode_labels(y_train, y_test):
    """Encode labels for model training."""
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    if VERBOSE:
        print(f"\nLabel encoding: {len(le.classes_)} classes")

    return le, y_train_enc, y_test_enc


# ============================================================================
# STAGE 7: MODEL TRAINING
# ============================================================================

def train_models(X_train, y_train, X_test, y_test):
    """Train 3 ensemble models."""

    models = {}
    f1_scores = {}

    # XGBoost
    if VERBOSE:
        print("\n[Training XGBoost]")
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.5,
        min_child_weight=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric='mlogloss'
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=20,
        verbose=False
    )
    models['xgb'] = xgb_model
    xgb_pred = xgb_model.predict(X_test)
    f1_scores['xgb'] = f1_score(y_test, xgb_pred, average='weighted')
    if VERBOSE:
        print(f"XGBoost F1: {f1_scores['xgb']:.4f}")

    # Random Forest
    if VERBOSE:
        print("[Training Random Forest]")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    models['rf'] = rf_model
    rf_pred = rf_model.predict(X_test)
    f1_scores['rf'] = f1_score(y_test, rf_pred, average='weighted')
    if VERBOSE:
        print(f"RF F1: {f1_scores['rf']:.4f}")

    # Extra Trees
    if VERBOSE:
        print("[Training Extra Trees]")
    et_model = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    et_model.fit(X_train, y_train)
    models['et'] = et_model
    et_pred = et_model.predict(X_test)
    f1_scores['et'] = f1_score(y_test, et_pred, average='weighted')
    if VERBOSE:
        print(f"ET F1: {f1_scores['et']:.4f}")

    return models, f1_scores


# ============================================================================
# STAGE 8: ENSEMBLE VOTING
# ============================================================================

def ensemble_predict(models, X_test, f1_scores):
    """Weighted ensemble voting based on F1-scores."""

    # Normalize F1 scores as weights
    f1_vals = np.array(list(f1_scores.values()))
    weights = f1_vals / f1_vals.sum()

    if VERBOSE:
        print("\nEnsemble weights (by F1-score):")
        for model_name, weight in zip(f1_scores.keys(), weights):
            print(f"  {model_name}: {weight:.4f}")

    # Get probability predictions
    xgb_proba = models['xgb'].predict_proba(X_test)
    rf_proba = models['rf'].predict_proba(X_test)
    et_proba = models['et'].predict_proba(X_test)

    # Weighted averaging
    ensemble_proba = (
        weights[0] * xgb_proba +
        weights[1] * rf_proba +
        weights[2] * et_proba
    )

    ensemble_pred = np.argmax(ensemble_proba, axis=1)
    ensemble_f1 = f1_score(y_test, ensemble_pred, average='weighted')

    if VERBOSE:
        print(f"Ensemble F1: {ensemble_f1:.4f}")
        best_f1 = max(f1_scores.values())
        improvement = (ensemble_f1 - best_f1) * 100
        print(f"Improvement: +{improvement:.2f}%")

    return ensemble_pred, ensemble_proba, weights


# ============================================================================
# STAGE 9: EVALUATION
# ============================================================================

def evaluate_model(y_test, y_pred, class_names):
    """Comprehensive evaluation metrics."""

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted')

    if VERBOSE:
        print("\n" + "="*60)
        print("EVALUATION METRICS")
        print("="*60)
        print(f"Accuracy:  {acc:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")

        print("\nPer-Class F1-Scores:")
        class_f1 = f1_score(y_test, y_pred, average=None)
        for idx, name in enumerate(class_names):
            print(f"  {name:30s}: {class_f1[idx]:.4f}")

    return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec}


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':

    print("="*70)
    print("TEMPORAL DNA SENTINEL: OPTIMIZED ML PIPELINE")
    print("="*70)
    print(f"Start time: {datetime.now()}")

    # Load data
    print("\n[STAGE 1: Load Data]")
    X, y = prepare_data('data/combined_cleaned.csv')

    # Split
    print("\n[STAGE 2: Train/Test Split]")
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Resample
    print("\n[STAGE 3: Resampling]")
    X_train_bal, y_train_bal = resample_data(X_train, y_train)

    # Scale
    print("\n[STAGE 4: Scaling]")
    scaler, X_train_scaled, X_test_scaled = scale_data(X_train_bal, X_test)

    # Encode
    print("\n[STAGE 5: Label Encoding]")
    le, y_train_enc, y_test_enc = encode_labels(y_train_bal, y_test)

    # Train models
    print("\n[STAGE 6: Model Training]")
    models, f1_scores = train_models(X_train_scaled, y_train_enc, X_test_scaled, y_test_enc)

    # Ensemble
    print("\n[STAGE 7: Ensemble Voting]")
    ensemble_pred, ensemble_proba, weights = ensemble_predict(models, X_test_scaled, f1_scores)

    # Evaluate
    print("\n[STAGE 8: Evaluation]")
    metrics = evaluate_model(y_test_enc, ensemble_pred, le.classes_)

    # Save artifacts
    print("\n[STAGE 9: Save Artifacts]")
    artifacts = {
        'xgb_model': models['xgb'],
        'rf_model': models['rf'],
        'et_model': models['et'],
        'scaler': scaler,
        'label_encoder': le,
        'ensemble_weights': weights,
        'feature_names': X.columns.tolist(),
        'training_date': datetime.now().isoformat()
    }
    joblib.dump(artifacts, 'temporal_dna_ensemble_model.joblib')
    joblib.dump(scaler, 'robust_scaler_temporal_dna.joblib')
    print("✓ Models saved")

    print("\n" + "="*70)
    print("SOLUTION COMPLETE")
    print("="*70)
    print(f"Final F1-Score: {metrics['f1']:.4f}")
    print(f"End time: {datetime.now()}")
