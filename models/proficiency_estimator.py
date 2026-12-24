"""
Automated Curriculum Design Using LLMs
Learner Proficiency Estimation Module (M1) - Inference & Profile Generator

Loads trained models (PyTorch Transformer Knowledge Tracer, HistGradientBoosting,
and RandomForest) for AI/ML and NLP to estimate a learner's 7-skill mastery vector
m = [m_1, ..., m_7] in [0, 1] and generate structured adaptation guidance for
the Curriculum Synthesis Engine.
"""

import os
import json
import joblib
import numpy as np
import torch

try:
    from models.proficiency_features import SUBJECT_CONFIG, encode_single_learner_profile
    from models.train_proficiency_model import TransformerKnowledgeTracer
except ImportError:
    from proficiency_features import SUBJECT_CONFIG, encode_single_learner_profile
    from train_proficiency_model import TransformerKnowledgeTracer

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
_MODEL_CACHE = {}


def load_m1_metrics():
    """Returns saved evaluation metrics for trained Learner Proficiency models."""
    metrics_path = os.path.join(ARTIFACTS_DIR, "m1_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {}


def _load_subject_models(subject_key):
    """Loads and caches scaler, sklearn models, and PyTorch Transformer KT for a subject."""
    if subject_key in _MODEL_CACHE:
        return _MODEL_CACHE[subject_key]

    scaler_path = os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_scaler.joblib")
    gb_path = os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_gb.joblib")
    rf_path = os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_rf.joblib")
    pt_path = os.path.join(ARTIFACTS_DIR, f"m1_{subject_key}_transformer.pt")

    if not all(os.path.exists(p) for p in [scaler_path, gb_path, rf_path, pt_path]):
        raise FileNotFoundError(
            f"Trained M1 artifacts for '{subject_key}' not found in {ARTIFACTS_DIR}. "
            "Run `python3 models/train_proficiency_model.py` first."
        )

    scaler = joblib.load(scaler_path)
    gb_model = joblib.load(gb_path)
    rf_model = joblib.load(rf_path)

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    kt_model = TransformerKnowledgeTracer(
        profile_dim=ckpt["profile_dim"],
        num_skills=ckpt["num_skills"],
        d_model=ckpt.get("d_model", 64),
        nhead=ckpt.get("nhead", 4),
        num_layers=ckpt.get("num_layers", 2),
        dropout=0.1,
    )
    kt_model.load_state_dict(ckpt["state_dict"])
    kt_model.eval()

    bundle = {
        "scaler": scaler,
        "gb": gb_model,
        "rf": rf_model,
        "transformer_kt": kt_model,
        "skill_names": ckpt["skill_names"],
        "feature_names": ckpt["feature_names"],
    }
    _MODEL_CACHE[subject_key] = bundle
    return bundle


def map_subject_to_m1_key(subject_label):
    """Maps a UI course/subject name to a trained M1 subject key ('AI_ML' or 'NLP')."""
    s = (subject_label or "").lower()
    if any(k in s for k in ["nlp", "natural language", "text", "generative ai", "llm", "rag"]):
        return "NLP"
    return "AI_ML"


def estimate_learner_proficiency(
    subject_key,
    profile_dict,
    observed_skills=None,
    model_choice="transformer_kt",
):
    """
    Estimates per-skill mastery scores in [0, 1] for a learner profile.

    Args:
        subject_key: "AI_ML" or "NLP"
        profile_dict: dict with keys like year_of_study, branch, prior_courses,
                      confidence (1-5), difficult_topics, challenges, goals,
                      interested_apps, learning_styles, weekly_time
        observed_skills: optional dict mapping skill_name (or index) -> rating (1-5)
                         or normalized score (0-1) for Knowledge Tracing conditioning
        model_choice: "transformer_kt", "hist_gradient_boosting", or "random_forest"

    Returns:
        dict with skill_mastery_vector, overall_mastery, estimated_level,
        weak_skills, developing_skills, strong_skills, textual_learner_profile.
    """
    if subject_key not in SUBJECT_CONFIG:
        raise ValueError(f"Unsupported subject_key '{subject_key}'. Expected one of {list(SUBJECT_CONFIG.keys())}.")

    bundle = _load_subject_models(subject_key)
    skill_names = bundle["skill_names"]
    num_skills = len(skill_names)

    X_df = encode_single_learner_profile(profile_dict, subject_key, include_confidence=True)
    # Ensure exact feature column alignment
    X_aligned = X_df[bundle["feature_names"]].values.astype(np.float32)
    X_scaled = bundle["scaler"].transform(X_aligned).astype(np.float32)

    # Parse optional observed skill scores (supports 1-5 survey scale or 0-1 normalized scale)
    obs_values = np.zeros((1, num_skills), dtype=np.float32)
    obs_mask = np.zeros((1, num_skills), dtype=np.float32)
    if observed_skills:
        for idx, s_name in enumerate(skill_names):
            val = None
            if s_name in observed_skills:
                val = observed_skills[s_name]
            elif idx in observed_skills:
                val = observed_skills[idx]
            if val is not None:
                val_f = float(val)
                # Convert 1-5 Likert rating to [0, 1] if > 1.0
                norm_v = (val_f - 1.0) / 4.0 if val_f > 1.0 else val_f
                obs_values[0, idx] = float(np.clip(norm_v, 0.0, 1.0))
                obs_mask[0, idx] = 1.0

    if model_choice == "hist_gradient_boosting":
        preds = np.clip(bundle["gb"].predict(X_scaled)[0], 0.0, 1.0)
        # Preserve directly observed assessments if provided
        for i in range(num_skills):
            if obs_mask[0, i] > 0.5:
                preds[i] = obs_values[0, i]
    elif model_choice == "random_forest":
        preds = np.clip(bundle["rf"].predict(X_scaled)[0], 0.0, 1.0)
        for i in range(num_skills):
            if obs_mask[0, i] > 0.5:
                preds[i] = obs_values[0, i]
    else:
        with torch.no_grad():
            preds = (
                bundle["transformer_kt"](
                    torch.tensor(X_scaled, dtype=torch.float32),
                    torch.tensor(obs_values, dtype=torch.float32),
                    torch.tensor(obs_mask, dtype=torch.float32),
                )[0]
                .numpy()
            )
            # Snap observed checkpoints to exact observed score
            for i in range(num_skills):
                if obs_mask[0, i] > 0.5:
                    preds[i] = obs_values[0, i]

    preds = [round(float(p), 3) for p in preds]
    skill_mastery = dict(zip(skill_names, preds))
    overall = round(float(np.mean(preds)), 3)

    if overall < 0.40:
        est_level = "Beginner"
    elif overall < 0.70:
        est_level = "Intermediate"
    else:
        est_level = "Advanced"

    weak_skills = [s for s, v in skill_mastery.items() if v < 0.45]
    developing_skills = [s for s, v in skill_mastery.items() if 0.45 <= v < 0.70]
    strong_skills = [s for s, v in skill_mastery.items() if v >= 0.70]

    # Build rich textual learner profile for Curriculum Synthesis Engine
    styles = profile_dict.get("learning_styles") or ["Hands-on coding exercises"]
    goals = profile_dict.get("goals") or ["Build projects for portfolio"]
    weekly_time = profile_dict.get("weekly_time", "2 to 5 hours")
    year_study = profile_dict.get("year_of_study", "3rd year")
    branch = profile_dict.get("branch", "CSE (AI&ML)")

    summary_lines = [
        f"Estimated Overall Proficiency: {est_level} (Mastery Score: {overall:.2f}/1.00).",
        f"Academic Background: {year_study}, {branch}; Weekly Time Budget: {weekly_time}.",
        f"Preferred Learning Styles: {', '.join(styles)}. Primary Goals: {', '.join(goals)}.",
    ]
    if weak_skills:
        summary_lines.append(
            f"Weak/Gap Skills (require foundational/remedial coverage): {', '.join(weak_skills)}."
        )
    if developing_skills:
        summary_lines.append(
            f"Developing Skills (reinforce with guided practice): {', '.join(developing_skills)}."
        )
    if strong_skills:
        summary_lines.append(
            f"Strong/Mastered Skills (accelerate to advanced/project depth): {', '.join(strong_skills)}."
        )

    return {
        "subject_key": subject_key,
        "subject_name": SUBJECT_CONFIG[subject_key]["display_name"],
        "model_used": model_choice,
        "skill_mastery_vector": skill_mastery,
        "overall_mastery": overall,
        "estimated_level": est_level,
        "weak_skills": weak_skills,
        "developing_skills": developing_skills,
        "strong_skills": strong_skills,
        "observed_count": int(obs_mask.sum()),
        "textual_learner_profile": " ".join(summary_lines),
    }


if __name__ == "__main__":
    sample_profile = {
        "year_of_study": "3rd year",
        "branch": "CSE (AI&ML)",
        "prior_courses": "Yes, briefly in another course",
        "confidence": 3,
        "difficult_topics": ["Mathematics for ML", "Neural networks and deep learning"],
        "challenges": "Understanding math formulas and implementing algorithms",
        "goals": ["Prepare for internships/jobs", "Build projects for portfolio"],
        "learning_styles": ["Hands-on coding exercises", "Projects and case studies"],
        "weekly_time": "2 to 5 hours",
    }
    try:
        res = estimate_learner_proficiency("AI_ML", sample_profile, observed_skills={0: 4, 1: 2})
        print(json.dumps(res, indent=2))
    except FileNotFoundError as e:
        print(e)
