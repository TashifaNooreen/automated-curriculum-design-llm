"""
Automated Curriculum Design Using LLMs
Learner Proficiency Estimation Module (M1) - Feature Engineering & Data Loader

Handles preprocessing, normalization, and feature extraction for both:
- AI/ML Student Proficiency Survey (40,018 responses)
- NLP Student Proficiency Survey (50,011 responses)
"""

import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SUBJECT_CONFIG = {
    "AI_ML": {
        "display_name": "AI & Machine Learning",
        "dataset_file": os.path.join(
            BASE_DIR, "Student_Proficiency_Survey_AI_ML_Responses_Expanded (1).xlsx"
        ),
        "sheet_name": "Form responses 1",
        "skill_names": [
            "Python Programming for Data Tasks",
            "Mathematics for ML (Linear Algebra, Probability, Calculus)",
            "Classical ML Algorithms (Regression, Trees, SVM, k-NN)",
            "Model Evaluation & Cross-Validation",
            "Neural Networks (MLP, CNN, RNN Basics)",
            "Deep Learning Frameworks (TensorFlow / PyTorch / Keras)",
            "Building End-to-End AI/ML Applications",
        ],
        "skill_col_indices": [4, 5, 6, 7, 8, 9, 10],
        "confidence_col_index": 11,
        "year_col_index": 1,
        "branch_col_index": 2,
        "prior_course_col_index": 3,
        "difficult_col_index": 12,
        "challenges_col_index": 13,
        "goals_col_index": 14,
        "apps_col_index": 15,
        "style_col_index": 16,
        "time_col_index": 17,
        "specific_topics_col_index": 18,
        "source_col_index": 20,
        "difficult_tokens": [
            ("diff_math", "Mathematics for ML"),
            ("diff_conceptual", "Understanding ML algorithms conceptually"),
            ("diff_implement", "Implementing ML algorithms"),
            ("diff_nn_dl", "Neural networks and deep learning"),
            ("diff_end_to_end", "End-to-end AI/ML projects"),
            ("diff_tuning", "Hyperparameter tuning"),
            ("diff_metrics", "Choosing the right metrics"),
            ("diff_preproc", "Data preprocessing"),
        ],
        "app_tokens": [
            ("app_cv", "computer vision"),
            ("app_recsys", "recommendation"),
            ("app_timeseries", "time-series"),
            ("app_tabular", "tabular"),
            ("app_genai", "generative ai"),
            ("app_anomaly", "anomaly"),
        ],
    },
    "NLP": {
        "display_name": "Natural Language Processing (NLP)",
        "dataset_file": os.path.join(
            BASE_DIR, "Student_Proficiency_Survey_NLP_Responses_Expanded.xlsx"
        ),
        "sheet_name": "Form responses 1",
        "skill_names": [
            "Python Programming for Data Tasks",
            "Text Preprocessing (Tokenization, Stemming, Lemmatization)",
            "Bag-of-Words & TF-IDF Representations",
            "Word Embeddings (Word2Vec, GloVe, fastText)",
            "Sequence Models (RNN, LSTM, GRU)",
            "Transformers & Attention Mechanisms",
            "Building End-to-End NLP Applications",
        ],
        "skill_col_indices": [4, 5, 6, 7, 8, 9, 10],
        "confidence_col_index": 11,
        "year_col_index": 1,
        "branch_col_index": 2,
        "prior_course_col_index": 3,
        "difficult_col_index": 12,
        "challenges_col_index": 13,
        "goals_col_index": 14,
        "apps_col_index": 15,
        "style_col_index": 16,
        "time_col_index": 17,
        "specific_topics_col_index": 18,
        "source_col_index": 20,
        "difficult_tokens": [
            ("diff_preproc", "Text preprocessing"),
            ("diff_bow_tfidf", "Traditional ML for text"),
            ("diff_embeddings", "Word embeddings"),
            ("diff_seq_models", "Sequence models"),
            ("diff_transformers", "Transformers and attention"),
            ("diff_end_to_end", "End-to-end NLP projects"),
            ("diff_multilingual", "multilingual"),
            ("diff_topic", "Topic modelling"),
        ],
        "app_tokens": [
            ("app_sentiment", "sentiment analysis"),
            ("app_classification", "text classification"),
            ("app_ner", "named entity recognition"),
            ("app_qa", "question answering"),
            ("app_summarization", "text summarization"),
            ("app_chatbots", "chatbots"),
            ("app_mt", "machine translation"),
        ],
    },
}

YEAR_MAP = {
    "1st year": 1.0,
    "first year": 1.0,
    "2nd year": 2.0,
    "second year": 2.0,
    "3rd year": 3.0,
    "third year": 3.0,
    "4th year": 4.0,
    "fourth year / final year": 4.0,
    "fourth year": 4.0,
    "final year": 4.0,
    "postgraduate": 5.0,
}

PRIOR_COURSE_MAP = {
    "no, i am new to this area": 0.0,
    "no prior exposure": 0.0,
    "no, but i have self-studied": 1.0,
    "self-taught through online resources": 1.0,
    "yes, briefly in another course": 2.0,
    "basics through coursework only": 2.0,
    "yes, one or more courses": 3.0,
    "some hands-on project experience": 3.0,
    "significant experience (internship, job, advanced coursework)": 4.0,
}

TIME_MAP = {
    "less than 2 hours": 1.0,
    "2 to 5 hours": 2.0,
    "5 to 10 hours": 3.0,
    "more than 10 hours": 4.0,
}

GOAL_TOKENS = [
    ("goal_grades", "improve grades"),
    ("goal_portfolio", "portfolio"),
    ("goal_jobs", "internships/jobs"),
    ("goal_research", "research"),
    ("goal_interest", "personal interest"),
]

STYLE_TOKENS = [
    ("style_video", "video lectures"),
    ("style_hands_on", "hands-on coding"),
    ("style_projects", "projects and case studies"),
    ("style_reading", "reading notes"),
    ("style_quizzes", "quizzes and practice"),
    ("style_live", "live discussions"),
]

BRANCH_CATEGORIES = [
    "branch_cse_aiml",
    "branch_cse_core",
    "branch_data_science",
    "branch_other_eng",
]


def normalize_branch(val):
    """Maps messy free-text branch/major entries into canonical categories."""
    if pd.isna(val):
        return "branch_other_eng"
    s = re.sub(r"\s+", " ", str(val).strip().lower())
    if any(k in s for k in ["ai&ml", "ai/ml", "aiml", "ai & ml", "ai ml", "csm", "artificial intelligence"]):
        return "branch_cse_aiml"
    if any(k in s for k in ["data science", "csd", "cs-ds"]):
        return "branch_data_science"
    if any(k in s for k in ["cse", "computer science", "cs", "it", "information technology"]):
        return "branch_cse_core"
    return "branch_other_eng"


def _encode_tokens(series, tokens):
    text = series.fillna("").astype(str).str.lower()
    out = {}
    for col_name, pattern in tokens:
        out[col_name] = text.str.contains(re.escape(pattern.lower()), regex=True).astype(np.float32)
    return out


def extract_features_from_dataframe(df, subject_key, include_confidence=True):
    """
    Converts a raw survey DataFrame into engineered numeric feature matrix X
    and normalized target mastery matrix y in [0, 1].
    """
    cfg = SUBJECT_CONFIG[subject_key]

    # Ordinal encodings normalized to [0, 1]
    year_norm = (
        df.iloc[:, cfg["year_col_index"]]
        .fillna("3rd year")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(YEAR_MAP)
        .fillna(3.0)
        .astype(np.float32)
        / 5.0
    )

    prior_norm = (
        df.iloc[:, cfg["prior_course_col_index"]]
        .fillna("no, but i have self-studied")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(PRIOR_COURSE_MAP)
        .fillna(1.0)
        .astype(np.float32)
        / 3.0
    )

    time_norm = (
        df.iloc[:, cfg["time_col_index"]]
        .fillna("2 to 5 hours")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(TIME_MAP)
        .fillna(2.0)
        .astype(np.float32)
        / 4.0
    )

    features = {
        "year_norm": year_norm.values,
        "prior_course_norm": prior_norm.values,
        "time_norm": time_norm.values,
        "year_x_prior": (year_norm * prior_norm).values,
    }

    # Branch one-hot
    branch_cats = df.iloc[:, cfg["branch_col_index"]].apply(normalize_branch)
    for b_cat in BRANCH_CATEGORIES:
        features[b_cat] = (branch_cats == b_cat).astype(np.float32).values

    # Confidence feature (normalized 1-5 -> 0-1)
    if include_confidence:
        conf_raw = pd.to_numeric(df.iloc[:, cfg["confidence_col_index"]], errors="coerce").fillna(3.0)
        features["confidence_norm"] = ((conf_raw - 1.0) / 4.0).clip(0.0, 1.0).astype(np.float32).values

    # Multi-hot encodings
    diff_dict = _encode_tokens(df.iloc[:, cfg["difficult_col_index"]], cfg["difficult_tokens"])
    features.update({k: v.values for k, v in diff_dict.items()})
    features["difficult_topic_count"] = (
        np.sum(np.column_stack(list(diff_dict.values())), axis=1) / max(len(cfg["difficult_tokens"]), 1)
    ).astype(np.float32)

    goal_dict = _encode_tokens(df.iloc[:, cfg["goals_col_index"]], GOAL_TOKENS)
    features.update({k: v.values for k, v in goal_dict.items()})
    features["goal_count"] = (
        np.sum(np.column_stack(list(goal_dict.values())), axis=1) / len(GOAL_TOKENS)
    ).astype(np.float32)

    style_dict = _encode_tokens(df.iloc[:, cfg["style_col_index"]], STYLE_TOKENS)
    features.update({k: v.values for k, v in style_dict.items()})

    app_dict = _encode_tokens(df.iloc[:, cfg["apps_col_index"]], cfg["app_tokens"])
    features.update({k: v.values for k, v in app_dict.items()})
    features["app_interest_count"] = (
        np.sum(np.column_stack(list(app_dict.values())), axis=1) / max(len(cfg["app_tokens"]), 1)
    ).astype(np.float32)

    # Challenge & specific topic text signals
    chal_text = df.iloc[:, cfg["challenges_col_index"]].fillna("").astype(str).str.lower()
    features["has_math_challenge"] = chal_text.str.contains("math|formula|calculus|algebra", regex=True).astype(np.float32).values
    features["has_impl_challenge"] = chal_text.str.contains("implement|code|coding|program|debug", regex=True).astype(np.float32).values
    features["has_concept_challenge"] = chal_text.str.contains("concept|understand|confus|theory|basics", regex=True).astype(np.float32).values

    X_df = pd.DataFrame(features)

    # Target skill ratings (1-5 -> 0-1)
    y_raw = df.iloc[:, cfg["skill_col_indices"]].apply(pd.to_numeric, errors="coerce")
    y_norm = ((y_raw - 1.0) / 4.0).clip(0.0, 1.0).values.astype(np.float32)

    is_real = (
        df.iloc[:, cfg["source_col_index"]].astype(str).str.strip().str.lower() == "real"
    ).values

    return X_df, y_norm, is_real


def encode_single_learner_profile(profile_dict, subject_key, include_confidence=True):
    """
    Converts a single learner profile dictionary (from UI or API) into a 1-row
    feature DataFrame matching the training schema.
    """
    cfg = SUBJECT_CONFIG[subject_key]
    dummy_row = {i: "" for i in range(21)}
    dummy_row[cfg["year_col_index"]] = profile_dict.get("year_of_study", "3rd year")
    dummy_row[cfg["branch_col_index"]] = profile_dict.get("branch", "CSE (AI&ML)")
    dummy_row[cfg["prior_course_col_index"]] = profile_dict.get("prior_courses", "Yes, briefly in another course")
    dummy_row[cfg["confidence_col_index"]] = profile_dict.get("confidence", 3)
    dummy_row[cfg["difficult_col_index"]] = ", ".join(profile_dict.get("difficult_topics", []))
    dummy_row[cfg["challenges_col_index"]] = profile_dict.get("challenges", "")
    dummy_row[cfg["goals_col_index"]] = ", ".join(profile_dict.get("goals", []))
    dummy_row[cfg["apps_col_index"]] = ", ".join(profile_dict.get("interested_apps", []))
    dummy_row[cfg["style_col_index"]] = ", ".join(profile_dict.get("learning_styles", []))
    dummy_row[cfg["time_col_index"]] = profile_dict.get("weekly_time", "2 to 5 hours")
    dummy_row[cfg["source_col_index"]] = "Real"
    for idx in cfg["skill_col_indices"]:
        dummy_row[idx] = 3

    df_single = pd.DataFrame([dummy_row])
    X_df, _, _ = extract_features_from_dataframe(df_single, subject_key, include_confidence=include_confidence)
    return X_df


def load_subject_dataset(subject_key, include_confidence=True):
    """Loads the Excel survey for a subject and returns (X_df, y_norm, is_real, raw_df)."""
    cfg = SUBJECT_CONFIG[subject_key]
    df = pd.read_excel(cfg["dataset_file"], sheet_name=cfg["sheet_name"])
    # Drop rows with missing skill targets if any
    skill_cols = df.columns[cfg["skill_col_indices"]]
    df = df.dropna(subset=skill_cols).reset_index(drop=True)
    X_df, y_norm, is_real = extract_features_from_dataframe(df, subject_key, include_confidence=include_confidence)
    return X_df, y_norm, is_real, df
