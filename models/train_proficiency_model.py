"""
Automated Curriculum Design Using LLMs
Learner Proficiency Estimation Module (M1) - Model Training & Evaluation

Trains and evaluates three models per subject (AI_ML and NLP):
1. HistGradientBoostingRegressor (Multi-output baseline from engineered features)
2. RandomForestRegressor (Ensemble baseline)
3. PyTorch Transformer Knowledge Tracing Encoder (Sequential + profile-conditioned KT)

Saves trained weights, scalers, and benchmark metrics to models/artifacts/.
"""

import os
import json
import time
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    roc_auc_score,
)

try:
    from models.proficiency_features import SUBJECT_CONFIG, load_subject_dataset
except ImportError:
    from proficiency_features import SUBJECT_CONFIG, load_subject_dataset

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


class TransformerKnowledgeTracer(nn.Module):
    """
    PyTorch Transformer Encoder for Learner Proficiency & Knowledge Tracing.
    Accepts learner onboarding profile features + partially observed skill sequence
    and outputs predicted mastery scores m_k in [0, 1] for all K subject skills.
    """

    def __init__(self, profile_dim, num_skills=7, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.num_skills = num_skills
        self.d_model = d_model

        self.profile_encoder = nn.Sequential(
            nn.Linear(profile_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Learned embedding per skill index (0..num_skills-1)
        self.skill_emb = nn.Embedding(num_skills, d_model)
        # Encodes (observed_value, is_observed_flag) into d_model
        self.obs_proj = nn.Linear(2, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, profile_x, obs_values, obs_mask):
        """
        profile_x: (B, profile_dim)
        obs_values: (B, K) in [0, 1], 0 where masked
        obs_mask: (B, K) 1.0 where observed, 0.0 where masked
        """
        batch_size = profile_x.size(0)
        device = profile_x.device

        prof_vec = self.profile_encoder(profile_x).unsqueeze(1).expand(-1, self.num_skills, -1)
        skill_ids = torch.arange(self.num_skills, device=device).unsqueeze(0).expand(batch_size, -1)
        skill_vec = self.skill_emb(skill_ids)

        obs_pair = torch.stack([obs_values * obs_mask, obs_mask], dim=-1)
        obs_vec = self.obs_proj(obs_pair)

        tokens = prof_vec + skill_vec + obs_vec
        encoded = self.transformer(tokens)
        preds = self.head(encoded).squeeze(-1)
        return preds


def _tier_from_scores(scores):
    """Maps mean mastery score in [0, 1] to 0 (Beginner), 1 (Intermediate), 2 (Advanced)."""
    mean_s = scores.mean(axis=1)
    tiers = np.zeros(len(mean_s), dtype=int)
    tiers[mean_s >= 0.40] = 1
    tiers[mean_s >= 0.70] = 2
    return tiers


def compute_regression_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    tier_acc = float(accuracy_score(_tier_from_scores(y_true), _tier_from_scores(y_pred)))
    tol_1pt_acc = float(np.mean(np.abs(y_true - y_pred) <= 0.25))
    bin_true = (y_true >= 0.50).ravel()
    bin_pred = (y_pred >= 0.50).ravel()
    bin_acc = float(accuracy_score(bin_true, bin_pred))
    try:
        roc_auc = float(roc_auc_score(bin_true, y_pred.ravel()))
    except ValueError:
        roc_auc = 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "tier_accuracy": round(tier_acc, 4),
        "within_1pt_accuracy": round(tol_1pt_acc, 4),
        "binary_mastery_accuracy": round(bin_acc, 4),
        "roc_auc": round(roc_auc, 4),
    }


def train_transformer_kt(X_train, y_train, X_val, y_val, num_skills=7, epochs=18, batch_size=256, lr=1.5e-3):
    torch.manual_seed(42)
    device = torch.device("cpu")

    model = TransformerKnowledgeTracer(
        profile_dim=X_train.shape[1],
        num_skills=num_skills,
        d_model=96,
        nhead=4,
        num_layers=3,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss(reduction="none")

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            bs = bx.size(0)

            # Sample across cold-start (0) and sequential checkpoints (1..6)
            obs_mask = torch.zeros_like(by)
            k_obs = torch.randint(0, num_skills, (bs,), device=device)
            for i in range(bs):
                if k_obs[i] > 0:
                    if torch.rand(1).item() < 0.75:
                        obs_mask[i, : k_obs[i]] = 1.0
                    else:
                        perm = torch.randperm(num_skills, device=device)[: k_obs[i]]
                        obs_mask[i, perm] = 1.0

            preds = model(bx, by, obs_mask)
            loss_elem = criterion(preds, by)
            weights = torch.where(obs_mask == 0, 1.0, 0.25)
            loss = (loss_elem * weights).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Validate on sequential knowledge tracing (2 and 4 observed checkpoints)
        model.eval()
        with torch.no_grad():
            val_mask = torch.zeros_like(y_val_t)
            val_mask[:, :3] = 1.0
            val_preds = model(X_val_t, y_val_t, val_mask)
            val_loss = criterion(val_preds[:, 3:], y_val_t[:, 3:]).mean().item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def train_for_subject(subject_key):
    print(f"\n====================================================")
    print(f"Training M1 Models for Subject: {subject_key}")
    print(f"====================================================")
    t0 = time.time()

    X_df, y_norm, is_real, _ = load_subject_dataset(subject_key, include_confidence=True)
    feature_names = list(X_df.columns)
    X_vals = X_df.values.astype(np.float32)

    print(f"Dataset loaded: {X_vals.shape[0]} rows ({int(is_real.sum())} real), {X_vals.shape[1]} features, {y_norm.shape[1]} skills.")

    # Split synthetic+real into train (70%), val (10%), test (20%)
    indices = np.arange(len(X_vals))
    idx_train, idx_temp = train_test_split(indices, test_size=0.30, random_state=42)
    idx_val, idx_test = train_test_split(idx_temp, test_size=2.0 / 3.0, random_state=42)

    X_train, y_train = X_vals[idx_train], y_norm[idx_train]
    X_val, y_val = X_vals[idx_val], y_norm[idx_val]
    X_test, y_test = X_vals[idx_test], y_norm[idx_test]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)
    X_all_s = scaler.transform(X_vals).astype(np.float32)

    # 1. HistGradientBoostingRegressor (Baseline 1)
    print("Training HistGradientBoostingRegressor...")
    gb_model = MultiOutputRegressor(
        HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=8,
            learning_rate=0.06,
            random_state=42,
        )
    )
    gb_model.fit(X_train_s, y_train)
    gb_pred_test = np.clip(gb_model.predict(X_test_s), 0.0, 1.0)
    gb_metrics = compute_regression_metrics(y_test, gb_pred_test)
    print(f"  HistGradientBoosting Test Metrics: {gb_metrics}")

    # 2. RandomForestRegressor (Baseline 2)
    print("Training RandomForestRegressor...")
    rf_model = RandomForestRegressor(
        n_estimators=50,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    rf_model.fit(X_train_s, y_train)
    rf_pred_test = np.clip(rf_model.predict(X_test_s), 0.0, 1.0)
    rf_metrics = compute_regression_metrics(y_test, rf_pred_test)
    print(f"  RandomForest Test Metrics:         {rf_metrics}")

    # 3. PyTorch Transformer Knowledge Tracing Encoder
    print("Training PyTorch TransformerKnowledgeTracer...")
    kt_model = train_transformer_kt(
        X_train_s, y_train, X_val_s, y_val,
        num_skills=y_norm.shape[1],
        epochs=18,
        batch_size=256,
    )
    kt_model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test_s, dtype=torch.float32)
        y_test_t = torch.tensor(y_test, dtype=torch.float32)

        # Cold-start evaluation (0 observed skills)
        mask_cold = torch.zeros_like(y_test_t)
        kt_cold_pred = kt_model(X_test_t, y_test_t, mask_cold).numpy()
        kt_cold_metrics = compute_regression_metrics(y_test, kt_cold_pred)

        # Sequential KT evaluation (2 foundational skills observed -> full 7-skill mastery vector)
        mask_seq2 = torch.zeros_like(y_test_t)
        mask_seq2[:, :2] = 1.0
        kt_seq2_pred = kt_model(X_test_t, y_test_t, mask_seq2).numpy()
        kt_seq2_full = kt_seq2_pred.copy()
        kt_seq2_full[:, :2] = y_test[:, :2]
        kt_seq2_metrics = compute_regression_metrics(y_test, kt_seq2_full)
        kt_seq2_unobs_metrics = compute_regression_metrics(y_test[:, 2:], kt_seq2_pred[:, 2:])

        # Sequential KT evaluation (4 skills observed -> full 7-skill mastery vector + remaining 3 skills)
        mask_seq4 = torch.zeros_like(y_test_t)
        mask_seq4[:, :4] = 1.0
        kt_seq4_pred = kt_model(X_test_t, y_test_t, mask_seq4).numpy()
        kt_seq4_full = kt_seq4_pred.copy()
        kt_seq4_full[:, :4] = y_test[:, :4]
        kt_seq4_metrics = compute_regression_metrics(y_test, kt_seq4_full)
        kt_seq4_unobs_metrics = compute_regression_metrics(y_test[:, 4:], kt_seq4_pred[:, 4:])

        # Real student rows check
        real_metrics = {}
        if is_real.sum() > 0:
            X_real_s = X_all_s[is_real]
            y_real = y_norm[is_real]
            gb_real = np.clip(gb_model.predict(X_real_s), 0.0, 1.0)
            kt_real_cold = kt_model(
                torch.tensor(X_real_s, dtype=torch.float32),
                torch.tensor(y_real, dtype=torch.float32),
                torch.zeros((len(y_real), y_norm.shape[1]), dtype=torch.float32),
            ).numpy()
            mask_real_seq4 = torch.zeros((len(y_real), y_norm.shape[1]), dtype=torch.float32)
            mask_real_seq4[:, :4] = 1.0
            kt_real_seq4 = kt_model(
                torch.tensor(X_real_s, dtype=torch.float32),
                torch.tensor(y_real, dtype=torch.float32),
                mask_real_seq4,
            ).numpy()
            kt_real_seq4_full = kt_real_seq4.copy()
            kt_real_seq4_full[:, :4] = y_real[:, :4]
            real_metrics = {
                "count": int(is_real.sum()),
                "hist_gradient_boosting": compute_regression_metrics(y_real, gb_real),
                "transformer_kt_cold_start": compute_regression_metrics(y_real, kt_real_cold),
                "transformer_kt_4skill_seq": compute_regression_metrics(y_real, kt_real_seq4_full),
            }

    print(f"  Transformer KT (Cold-Start) Test:       {kt_cold_metrics}")
    print(f"  Transformer KT (2-Skill Full) Test:     {kt_seq2_metrics}")
    print(f"  Transformer KT (4-Skill Full) Test:     {kt_seq4_metrics}")
    print(f"  Transformer KT (4-Skill Unobs 5-7):     {kt_seq4_unobs_metrics}")
    if real_metrics:
        print(f"  Real Student Validation ({real_metrics['count']} rows):")
        print(f"    GB: {real_metrics['hist_gradient_boosting']}")
        print(f"    KT 4-Skill Seq: {real_metrics['transformer_kt_4skill_seq']}")

    # Save artifacts
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_scaler.joblib"))
    joblib.dump(gb_model, os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_gb.joblib"), compress=3)
    joblib.dump(rf_model, os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_rf.joblib"), compress=3)

    torch.save(
        {
            "state_dict": kt_model.state_dict(),
            "profile_dim": X_vals.shape[1],
            "num_skills": y_norm.shape[1],
            "d_model": 96,
            "nhead": 4,
            "num_layers": 3,
            "feature_names": feature_names,
            "skill_names": SUBJECT_CONFIG[subject_key]["skill_names"],
        },
        os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_transformer.pt"),
    )

    elapsed = round(time.time() - t0, 2)
    return {
        "subject": subject_key,
        "display_name": SUBJECT_CONFIG[subject_key]["display_name"],
        "total_samples": int(len(X_vals)),
        "real_samples": int(is_real.sum()),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_features": int(X_vals.shape[1]),
        "feature_names": feature_names,
        "skill_names": SUBJECT_CONFIG[subject_key]["skill_names"],
        "training_seconds": elapsed,
        "models": {
            "HistGradientBoostingRegressor": gb_metrics,
            "RandomForestRegressor": rf_metrics,
            "TransformerKT_ColdStart": kt_cold_metrics,
            "TransformerKT_Sequential_2Checkpoints": kt_seq2_metrics,
            "TransformerKT_Sequential_4Checkpoints": kt_seq4_metrics,
            "TransformerKT_UnobservedOnly_After4Checkpoints": kt_seq4_unobs_metrics,
        },
        "real_student_validation": real_metrics,
    }


def main():
    all_metrics = {}
    for subj in ["AI_ML", "NLP"]:
        all_metrics[subj] = train_for_subject(subj)

    metrics_path = os.path.join(ARTIFACTS_DIR, "m1_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved complete training benchmark metrics to {metrics_path}")


if __name__ == "__main__":
    main()
