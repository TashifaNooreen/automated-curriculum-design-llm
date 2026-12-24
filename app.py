"""
Automated Curriculum Design Using LLMs
Streamlit Web Application (Team 32)
Department of CSE (AI&ML), Vardhaman College of Engineering
Guide: Mr. N.S.S.S. Girish Kumar
"""

import os
import json
import streamlit as st
import pandas as pd

# Import backend model engines
from models.curriculum_generator import generate_curriculum
from models.job_fetcher import fetch_jobs
from models.skill_extractor import extract_skills, build_demand_report
from models.gartner_fetcher import get_gartner_tech_trends
from models.proficiency_features import SUBJECT_CONFIG
from models.proficiency_estimator import (
    estimate_learner_proficiency,
    load_m1_metrics,
    map_subject_to_m1_key,
)

# Page Configuration
st.set_page_config(
    page_title="Automated Curriculum Design using LLMs",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .badge-proficiency {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-synthesis {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-industry {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .skill-pill {
        display: inline-block;
        background-color: #EEF2FF;
        color: #3730A3;
        padding: 3px 8px;
        border-radius: 6px;
        margin: 2px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .gap-pill {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 3px 8px;
        border-radius: 6px;
        margin: 2px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .strong-pill {
        display: inline-block;
        background-color: #DCFCE7;
        color: #166534;
        padding: 3px 8px;
        border-radius: 6px;
        margin: 2px;
        font-size: 0.8rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Preset AI Subject Templates
AI_SUBJECT_PRESETS = {
    "Machine Learning": {
        "title": "Introduction to Machine Learning",
        "objectives": "Understand core ML concepts, build simple predictive models, evaluate performance metrics, and deploy basic pipelines.",
        "student_notes": "Students have completed basic Python programming; no prior statistics background.",
        "search_queries": "machine learning engineer, data scientist"
    },
    "Natural Language Processing (NLP)": {
        "title": "Natural Language Processing & Text Analytics",
        "objectives": "Master text preprocessing, tokenization, embeddings, transformer architectures (BERT, GPT), sentiment analysis, and topic modeling.",
        "student_notes": "Students know fundamental Python and basic linear algebra.",
        "search_queries": "nlp engineer, natural language processing specialist"
    },
    "Computer Vision": {
        "title": "Computer Vision & Deep Learning for Image Analysis",
        "objectives": "Explore image filtering, convolutional neural networks (CNNs), object detection (YOLO), segmentation, and OpenCV in Python.",
        "student_notes": "Students have basic knowledge of Python and array operations (NumPy).",
        "search_queries": "computer vision engineer, image processing engineer"
    },
    "Generative AI & LLMs": {
        "title": "Generative AI, Prompt Engineering & RAG Architecture",
        "objectives": "Build applications using Large Language Models, prompt engineering, vector databases (Pinecone, Chroma), RAG pipelines, and agentic workflows.",
        "student_notes": "Students know Python web development basics (FastAPI/Flask) and basic API usage.",
        "search_queries": "generative ai engineer, llm engineer, ai developer"
    },
    "Deep Learning & Neural Networks": {
        "title": "Deep Learning with PyTorch & TensorFlow",
        "objectives": "Master multi-layer perceptrons, backpropagation, CNNs, RNNs, LSTMs, transformers, and model optimization techniques.",
        "student_notes": "Students have completed introductory Machine Learning.",
        "search_queries": "deep learning engineer, ai researcher"
    },
    "MLOps & AI Engineering": {
        "title": "MLOps: Machine Learning Operations & Model Deployment",
        "objectives": "Learn model version control, CI/CD for machine learning, Docker containerization, REST API serving, and MLflow tracking.",
        "student_notes": "Students know basic ML model training and Git version control.",
        "search_queries": "mlops engineer, ai platform engineer"
    },
    "AI Ethics, Governance & Security": {
        "title": "AI Ethics, Governance, Safety & Compliance",
        "objectives": "Examine algorithmic bias, model explainability (SHAP/LIME), AI privacy, regulatory frameworks, and guardrails for generative models.",
        "student_notes": "Open to all students interested in responsible AI and compliance.",
        "search_queries": "ai governance specialist, ai ethics researcher"
    },
    "Custom / User Defined": {
        "title": "",
        "objectives": "",
        "student_notes": "",
        "search_queries": "ai engineer, data scientist"
    }
}

MODEL_CHOICE_MAP = {
    "PyTorch Transformer Knowledge Tracer": "transformer_kt",
    "HistGradientBoosting Regressor": "hist_gradient_boosting",
    "Random Forest Regressor": "random_forest",
}


def load_industry_skills():
    """Loads stored multi-source industry skill demand data."""
    demand_file = "industry_skill_demand.json"
    if os.path.exists(demand_file):
        with open(demand_file, "r") as f:
            return json.load(f)
    return None


def convert_curriculum_to_markdown(data):
    """Converts generated JSON curriculum into a formatted Markdown syllabus."""
    if not data:
        return ""
    md = f"# {data.get('course_title', 'Course Syllabus')}\n\n"
    md += f"**Academic Level:** {data.get('level', 'N/A')}  \n"
    md += f"**Duration:** {data.get('duration_weeks', 'N/A')} Weeks  \n\n"

    if data.get("learner_adaptation_summary"):
        md += f"## Learner Proficiency Adaptation\n{data.get('learner_adaptation_summary')}\n\n"

    md += "## Course Outcomes\n"
    for co in data.get("course_outcomes", []):
        md += f"- {co}\n"

    md += "\n## Weekly Modules\n\n"
    for m in data.get("modules", []):
        md += f"### Week {m.get('week', '')}: {m.get('module_title', '')}\n"
        md += "**Topics Covered:**\n"
        for t in m.get("topics", []):
            md += f"- {t}\n"
        md += "\n**Learning Outcomes:**\n"
        for lo in m.get("learning_outcomes", []):
            md += f"- {lo}\n"
        if m.get("skills_covered"):
            md += f"\n**Skills Addressed:** {', '.join(m.get('skills_covered', []))}\n"
        if m.get("suggested_resources"):
            md += "\n**Suggested Resources:**\n"
            for r in m.get("suggested_resources", []):
                md += f"- {r}\n"
        md += "\n---\n\n"

    if data.get("project_ideas"):
        md += "## Capstone Project Ideas\n"
        for p in data.get("project_ideas", []):
            md += f"- {p}\n"

    align = data.get("industry_skill_alignment")
    if align:
        md += "\n## Industry Skill Alignment\n"
        md += f"**Integrated Skills:** {', '.join(align.get('skills_integrated', []))}  \n"
        md += f"**Summary:** {align.get('alignment_summary', '')}\n"

    return md


def render_proficiency_result(prof):
    """Renders estimated skill mastery vector and learner gaps."""
    p_col1, p_col2, p_col3 = st.columns(3)
    p_col1.metric("Estimated Proficiency Level", prof["estimated_level"])
    p_col2.metric("Overall Mastery Score", f"{prof['overall_mastery']:.2f} / 1.00")
    p_col3.metric("Observed Checkpoints", f"{prof['observed_count']} / {len(prof['skill_mastery_vector'])}")

    df_mastery = pd.DataFrame({
        "Skill": list(prof["skill_mastery_vector"].keys()),
        "Mastery Score": list(prof["skill_mastery_vector"].values()),
    })
    st.bar_chart(data=df_mastery, x="Skill", y="Mastery Score", color="#166534", use_container_width=True)

    if prof["weak_skills"]:
        st.markdown(
            "**Gap / Weak Skills (Need Foundational Scaffolding):** "
            + "".join([f'<span class="gap-pill">{s}</span>' for s in prof["weak_skills"]]),
            unsafe_allow_html=True,
        )
    if prof["strong_skills"]:
        st.markdown(
            "**Strong / Mastered Skills (Accelerate Content):** "
            + "".join([f'<span class="strong-pill">{s}</span>' for s in prof["strong_skills"]]),
            unsafe_allow_html=True,
        )
    st.caption(prof["textual_learner_profile"])


# --- MAIN APP HEADER ---
st.markdown('<div class="main-header">Automated Curriculum Design Using LLMs</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Team 32 — Vardhaman College of Engineering (Department of CSE AI&ML)</div>', unsafe_allow_html=True)

# --- SIDEBAR ---
st.sidebar.title("System Control Panel")

st.sidebar.markdown("### System Component Status")
st.sidebar.markdown('<span class="badge-proficiency">Learner Proficiency Estimation</span>', unsafe_allow_html=True)
st.sidebar.caption("Active — Trained on AI/ML (40,018) & NLP (50,011) student survey responses using PyTorch Transformer Knowledge Tracing & Gradient Boosting.")

st.sidebar.markdown('<span class="badge-industry">Industry Skill Intelligence</span>', unsafe_allow_html=True)
st.sidebar.caption("Active — Multi-source fusion of Adzuna job market & Gartner strategic trends.")

st.sidebar.markdown('<span class="badge-synthesis">Curriculum Synthesis Engine</span>', unsafe_allow_html=True)
st.sidebar.caption("Active — Groq LLM synthesis engine generating learner-adaptive, structured curricula.")

st.sidebar.divider()

st.sidebar.markdown("### Team Details")
st.sidebar.markdown("""
- **B. Hansika Reddy** (23881A6671)
- **P. Shravani Mudhiraj** (23881A66A3)
- **Tashifa Nooreen** (23881A66B8)
- **Guide:** Mr. N.S.S.S. Girish Kumar, Assistant Professor
""")

# Load or Initialize Session State
if "industry_live_data" not in st.session_state:
    st.session_state["industry_live_data"] = load_industry_skills()

industry_skill_data = st.session_state["industry_live_data"]
proficiency_metrics = load_m1_metrics()

# --- TABS LAYOUT (Curriculum Generator FIRST) ---
tab_generator, tab_proficiency, tab_skill_intel, tab_overview, tab_export = st.tabs([
    "Curriculum Generator",
    "Learner Proficiency Estimation",
    "Industry Skill Intelligence",
    "Overview & Architecture",
    "Export & Download",
])

# ==========================================
# TAB 1 (PRIMARY): CURRICULUM GENERATOR
# ==========================================
with tab_generator:
    st.subheader("Curriculum Generator")
    st.write("Select any AI Subject domain or enter custom course parameters, integrate trained Learner Proficiency Estimation and Industry Skill Intelligence, and synthesize an adaptive curriculum.")

    selected_subject = st.selectbox(
        "Select AI Subject / Specialization Domain:",
        options=list(AI_SUBJECT_PRESETS.keys()),
        index=0
    )

    preset_data = AI_SUBJECT_PRESETS[selected_subject]
    default_prof_key = map_subject_to_m1_key(selected_subject)

    active_proficiency = st.session_state.get("estimated_proficiency")
    use_trained_proficiency = st.checkbox(
        "Use Trained Learner Proficiency Estimation Model (PyTorch Transformer / Gradient Boosting)",
        value=True,
    )

    cohort_observed = None
    if use_trained_proficiency:
        if active_proficiency:
            st.info(
                f"Active Learner Proficiency Profile ({active_proficiency['subject_name']} — {active_proficiency['model_used']}): "
                f"Level = {active_proficiency['estimated_level']} | Overall Mastery = {active_proficiency['overall_mastery']:.2f}. "
                "You can customize cohort parameters below or in the Learner Proficiency Estimation tab."
            )
        else:
            st.caption("No custom cohort estimated yet — generating below will automatically run the trained Learner Proficiency model with the cohort settings below (or configure details in the Learner Proficiency Estimation tab).")

        with st.expander("Configure Target Cohort for Proficiency Estimation", expanded=False):
            c_p1, c_p2, c_p3 = st.columns(3)
            with c_p1:
                cohort_subject_key = st.selectbox(
                    "Trained Survey Domain",
                    options=["AI_ML", "NLP"],
                    index=0 if default_prof_key == "AI_ML" else 1,
                    format_func=lambda k: SUBJECT_CONFIG[k]["display_name"],
                    key="gen_cohort_subj",
                )
                cohort_year = st.selectbox(
                    "Year of Study",
                    ["1st year", "2nd year", "3rd year", "4th year", "Postgraduate"],
                    index=2,
                    key="gen_cohort_year",
                )
                cohort_branch = st.selectbox(
                    "Branch / Major",
                    ["CSE (AI&ML)", "CSE", "Data Science", "Other Engineering"],
                    index=0,
                    key="gen_cohort_branch",
                )
            with c_p2:
                cohort_prior = st.selectbox(
                    "Prior Coursework",
                    [
                        "No, I am new to this area",
                        "No, but I have self-studied",
                        "Yes, briefly in another course",
                        "Yes, one or more courses",
                    ],
                    index=2,
                    key="gen_cohort_prior",
                )
                cohort_conf = st.slider("Self-Assessed Confidence (1-5)", 1, 5, 3, key="gen_cohort_conf")
                cohort_time = st.selectbox(
                    "Weekly Time Commitment",
                    ["Less than 2 hours", "2 to 5 hours", "5 to 10 hours", "More than 10 hours"],
                    index=1,
                    key="gen_cohort_time",
                )
            with c_p3:
                cohort_model_label = st.selectbox(
                    "Estimation Model",
                    list(MODEL_CHOICE_MAP.keys()),
                    index=0,
                    key="gen_cohort_model",
                )
                cohort_styles = st.multiselect(
                    "Preferred Learning Styles",
                    [
                        "Video lectures",
                        "Hands-on coding exercises",
                        "Projects and case studies",
                        "Reading notes / articles",
                        "Quizzes and practice problems",
                    ],
                    default=["Hands-on coding exercises", "Projects and case studies"],
                    key="gen_cohort_styles",
                )
                cohort_goals = st.multiselect(
                    "Learning Goals",
                    [
                        "Prepare for internships/jobs",
                        "Build projects for portfolio",
                        "Improve grades / academic performance",
                        "Research / higher studies",
                    ],
                    default=["Prepare for internships/jobs", "Build projects for portfolio"],
                    key="gen_cohort_goals",
                )

            diff_options = [pat for _, pat in SUBJECT_CONFIG[cohort_subject_key]["difficult_tokens"]]
            cohort_difficult = st.multiselect(
                "Reported Difficult Topics",
                options=diff_options,
                default=diff_options[:2],
                key="gen_cohort_diff",
            )

            use_checkpoints = st.checkbox("Provide Foundational Skill Checkpoints (Sequential Knowledge Tracing)", value=False, key="gen_use_ckpt")
            if use_checkpoints:
                sk_list = SUBJECT_CONFIG[cohort_subject_key]["skill_names"]
                ck1, ck2 = st.columns(2)
                with ck1:
                    s0_val = st.slider(f"Checkpoint 1: {sk_list[0]} (1-5)", 1, 5, 3, key="gen_ck0")
                with ck2:
                    s1_val = st.slider(f"Checkpoint 2: {sk_list[1]} (1-5)", 1, 5, 2, key="gen_ck1")
                cohort_observed = {0: s0_val, 1: s1_val}

            if st.button("Estimate Proficiency Now", key="gen_run_prof_btn"):
                cohort_profile = {
                    "year_of_study": cohort_year,
                    "branch": cohort_branch,
                    "prior_courses": cohort_prior,
                    "confidence": cohort_conf,
                    "weekly_time": cohort_time,
                    "learning_styles": cohort_styles,
                    "goals": cohort_goals,
                    "difficult_topics": cohort_difficult,
                }
                est_res = estimate_learner_proficiency(
                    subject_key=cohort_subject_key,
                    profile_dict=cohort_profile,
                    observed_skills=cohort_observed,
                    model_choice=MODEL_CHOICE_MAP[cohort_model_label],
                )
                st.session_state["estimated_proficiency"] = est_res
                active_proficiency = est_res
                st.success(f"Estimated Level: {est_res['estimated_level']} (Overall Mastery: {est_res['overall_mastery']:.2f})")

    with st.form("curriculum_form"):
        col_f1, col_f2 = st.columns(2)

        with col_f1:
            course_title = st.text_input(
                "Course Title",
                preset_data["title"] if preset_data["title"] else "Advanced Artificial Intelligence",
                key=f"title_{selected_subject}",
            )
            level_options = [
                "Undergraduate - Beginner",
                "Undergraduate - Intermediate",
                "Postgraduate - Advanced",
                "Diploma / Professional Certification",
            ]
            default_level_idx = 0
            if active_proficiency:
                if active_proficiency["estimated_level"] == "Intermediate":
                    default_level_idx = 1
                elif active_proficiency["estimated_level"] == "Advanced":
                    default_level_idx = 2
            level = st.selectbox("Academic Level", level_options, index=default_level_idx)
            duration_weeks = st.slider("Course Duration (Weeks)", 2, 12, 6)

        with col_f2:
            objectives = st.text_area(
                "Course Objectives",
                preset_data["objectives"] if preset_data["objectives"] else "Master core principles and practical implementations in AI.",
                key=f"obj_{selected_subject}",
            )
            student_notes = st.text_input(
                "Additional Educator / Learner Background Notes",
                preset_data["student_notes"] if preset_data["student_notes"] else "Students have completed basic programming and math prerequisites.",
                key=f"notes_{selected_subject}",
            )

        st.markdown("#### Integrate Industry Skill Demand")
        if industry_skill_data and industry_skill_data.get("skills_ranked"):
            top_extracted = [s["skill_name"] for s in industry_skill_data["skills_ranked"][:25]]
            selected_skills = st.multiselect(
                "Select In-Demand Industry Skills to embed in Curriculum:",
                options=top_extracted,
                default=top_extracted[:6] if len(top_extracted) >= 6 else top_extracted
            )
        else:
            selected_skills = st.text_input("Enter comma-separated skills", "Python, SQL, Scikit-Learn, MLOps, RAG Architecture")
            selected_skills = [s.strip() for s in selected_skills.split(",")]

        submit_btn = st.form_submit_button("Generate Curriculum with Groq LLM", type="primary", use_container_width=True)

    if submit_btn:
        if not os.getenv("GROQ_API_KEY"):
            st.error("GROQ_API_KEY missing from .env file. Please check API key configuration.")
        else:
            prof_for_gen = None
            if use_trained_proficiency:
                if active_proficiency:
                    prof_for_gen = active_proficiency
                else:
                    cohort_profile = {
                        "year_of_study": cohort_year,
                        "branch": cohort_branch,
                        "prior_courses": cohort_prior,
                        "confidence": cohort_conf,
                        "weekly_time": cohort_time,
                        "learning_styles": cohort_styles,
                        "goals": cohort_goals,
                        "difficult_topics": cohort_difficult,
                    }
                    prof_for_gen = estimate_learner_proficiency(
                        subject_key=cohort_subject_key,
                        profile_dict=cohort_profile,
                        observed_skills=cohort_observed,
                        model_choice=MODEL_CHOICE_MAP[cohort_model_label],
                    )
                    st.session_state["estimated_proficiency"] = prof_for_gen

            with st.spinner("Groq API is synthesizing your learner-adaptive, industry-aligned curriculum..."):
                try:
                    curriculum_output = generate_curriculum(
                        course_title=course_title,
                        level=level,
                        duration_weeks=duration_weeks,
                        objectives=objectives,
                        industry_skills=selected_skills,
                        student_proficiency_notes=student_notes,
                        proficiency_result=prof_for_gen,
                    )
                    if curriculum_output:
                        st.session_state["generated_curriculum"] = curriculum_output
                        st.success("Curriculum generated successfully using Groq API.")
                    else:
                        st.error("Failed to parse LLM output. Please try again.")
                except Exception as e:
                    st.error(f"Error during curriculum generation: {e}")

    # Display Generated Results
    if "generated_curriculum" in st.session_state and st.session_state["generated_curriculum"]:
        curr = st.session_state["generated_curriculum"]

        st.divider()
        st.markdown(f"### {curr.get('course_title', 'Generated Curriculum')}")
        st.caption(f"**Level:** {curr.get('level')} | **Duration:** {curr.get('duration_weeks')} Weeks")

        if curr.get("learner_adaptation_summary"):
            st.info(f"**Learner Proficiency Adaptation:** {curr.get('learner_adaptation_summary')}")

        # Industry Alignment Callout
        align = curr.get("industry_skill_alignment")
        if align:
            st.success(f"**Industry Alignment:** {align.get('alignment_summary', '')}")
            st.markdown("**Skills Integrated:** " + "".join([f'<span class="skill-pill">{s}</span>' for s in align.get("skills_integrated", [])]), unsafe_allow_html=True)
            st.write("")

        # Course Outcomes
        st.markdown("#### Course Outcomes (COs)")
        for i, co in enumerate(curr.get("course_outcomes", []), 1):
            st.markdown(f"**CO{i}:** {co}")

        # Modules Accordion
        st.markdown("#### Weekly Modules Breakdown")
        for module in curr.get("modules", []):
            with st.expander(f"Week {module.get('week')}: {module.get('module_title')}", expanded=True):
                m_col_left, m_col_right = st.columns([2, 1])

                with m_col_left:
                    st.markdown("**Topics Covered:**")
                    for t in module.get("topics", []):
                        st.markdown(f"- {t}")

                    st.markdown("**Module Learning Outcomes:**")
                    for lo in module.get("learning_outcomes", []):
                        st.markdown(f"- {lo}")

                with m_col_right:
                    if module.get("skills_covered"):
                        st.markdown("**Skills Addressed:**")
                        for s in module.get("skills_covered", []):
                            st.markdown(f'<span class="skill-pill">{s}</span>', unsafe_allow_html=True)
                        st.write("")

                    if module.get("suggested_resources"):
                        st.markdown("**Resources:**")
                        for r in module.get("suggested_resources", []):
                            st.markdown(f"- {r}")

        # Capstone Project Ideas
        if curr.get("project_ideas"):
            st.markdown("#### Recommended Capstone Projects")
            for proj in curr.get("project_ideas", []):
                st.info(proj)

# ==========================================
# TAB 2: LEARNER PROFICIENCY ESTIMATION
# ==========================================
with tab_proficiency:
    st.subheader("Learner Proficiency Estimation")
    st.write("Trained on student survey datasets across AI & Machine Learning (40,018 responses) and Natural Language Processing (50,011 responses) using PyTorch Transformer Knowledge Tracing, HistGradientBoosting, and Random Forest models.")

    with st.form("proficiency_estimation_form"):
        pe_col1, pe_col2 = st.columns(2)
        with pe_col1:
            pe_subject = st.selectbox(
                "Subject Survey Model",
                options=["AI_ML", "NLP"],
                format_func=lambda k: SUBJECT_CONFIG[k]["display_name"],
            )
            pe_model = st.selectbox("Model Architecture", list(MODEL_CHOICE_MAP.keys()))
            pe_year = st.selectbox("Year of Study", ["1st year", "2nd year", "3rd year", "4th year", "Postgraduate"], index=2)
            pe_branch = st.selectbox("Branch / Major", ["CSE (AI&ML)", "CSE", "Data Science", "Other Engineering"], index=0)
            pe_prior = st.selectbox(
                "Prior Coursework Experience",
                [
                    "No, I am new to this area",
                    "No, but I have self-studied",
                    "Yes, briefly in another course",
                    "Yes, one or more courses",
                ],
                index=1,
            )

        with pe_col2:
            pe_conf = st.slider("Self-Assessed Implementation Confidence (1 = Very Low, 5 = Very High)", 1, 5, 3)
            pe_time = st.selectbox(
                "Weekly Time Commitment",
                ["Less than 2 hours", "2 to 5 hours", "5 to 10 hours", "More than 10 hours"],
                index=1,
            )
            pe_styles = st.multiselect(
                "Preferred Learning Styles",
                [
                    "Video lectures",
                    "Hands-on coding exercises",
                    "Projects and case studies",
                    "Reading notes / articles",
                    "Quizzes and practice problems",
                    "Live discussions / doubt-solving",
                ],
                default=["Hands-on coding exercises", "Video lectures"],
            )
            pe_goals = st.multiselect(
                "Primary Learning Goals",
                [
                    "Prepare for internships/jobs",
                    "Build projects for portfolio",
                    "Improve grades / academic performance",
                    "Research / higher studies",
                    "Personal interest",
                ],
                default=["Prepare for internships/jobs", "Build projects for portfolio"],
            )
            pe_challenges = st.text_input("Key Learning Challenges", "Implementing algorithms from scratch and math foundations")

        diff_opts = [pat for _, pat in SUBJECT_CONFIG[pe_subject]["difficult_tokens"]]
        pe_diff = st.multiselect("Topics Found Difficult", options=diff_opts, default=diff_opts[:2])

        st.markdown("#### Optional Sequential Knowledge Tracing Checkpoints")
        st.caption("Supply known mastery scores for initial foundational skills to let the PyTorch Transformer Knowledge Tracer condition its predictions across downstream skills.")
        pe_use_obs = st.checkbox("Include Foundational Assessment Checkpoints", value=True)
        sk_names = SUBJECT_CONFIG[pe_subject]["skill_names"]
        obs_c1, obs_c2, obs_c3 = st.columns(3)
        with obs_c1:
            obs_0 = st.slider(f"{sk_names[0]} (1-5)", 1, 5, 4)
        with obs_c2:
            obs_1 = st.slider(f"{sk_names[1]} (1-5)", 1, 5, 2)
        with obs_c3:
            obs_2 = st.slider(f"{sk_names[2]} (1-5)", 1, 5, 3)

        pe_submit = st.form_submit_button("Estimate Skill Mastery Vector", type="primary", use_container_width=True)

    if pe_submit:
        profile_payload = {
            "year_of_study": pe_year,
            "branch": pe_branch,
            "prior_courses": pe_prior,
            "confidence": pe_conf,
            "weekly_time": pe_time,
            "learning_styles": pe_styles,
            "goals": pe_goals,
            "challenges": pe_challenges,
            "difficult_topics": pe_diff,
        }
        obs_dict = {0: obs_0, 1: obs_1, 2: obs_2} if pe_use_obs else None
        result_prof = estimate_learner_proficiency(
            subject_key=pe_subject,
            profile_dict=profile_payload,
            observed_skills=obs_dict,
            model_choice=MODEL_CHOICE_MAP[pe_model],
        )
        st.session_state["estimated_proficiency"] = result_prof
        st.success("Skill Mastery Vector estimated and linked to the Curriculum Generator tab.")

    if "estimated_proficiency" in st.session_state and st.session_state["estimated_proficiency"]:
        st.divider()
        st.markdown("### Estimated Skill Mastery Vector")
        render_proficiency_result(st.session_state["estimated_proficiency"])

    st.divider()
    st.markdown("### Trained Model Evaluation Benchmarks")
    if not proficiency_metrics:
        st.warning("No benchmark metrics found. Run models/train_proficiency_model.py to train and evaluate models.")
    else:
        for s_key, s_info in proficiency_metrics.items():
            st.markdown(f"#### {s_info['display_name']} ({s_info['total_samples']:,} survey responses | {s_info['real_samples']} real student validations)")
            rows = []
            for m_name, m_vals in s_info.get("models", {}).items():
                rows.append({
                    "Model": m_name,
                    "MAE (0-1)": m_vals["mae"],
                    "R2 Score": m_vals["r2"],
                    "Tier Accuracy": f"{m_vals['tier_accuracy'] * 100:.2f}%",
                    "Within +-1 Level Acc": f"{m_vals.get('within_1pt_accuracy', 0) * 100:.2f}%",
                    "Binary Mastery Acc": f"{m_vals.get('binary_mastery_accuracy', 0) * 100:.2f}%",
                    "ROC-AUC": f"{m_vals.get('roc_auc', 0) * 100:.2f}%",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            real_val = s_info.get("real_student_validation")
            if real_val:
                kt_real = real_val.get("transformer_kt_4skill_seq") or real_val.get("transformer_kt_2skill_seq") or {}
                gb_real = real_val.get("hist_gradient_boosting", {})
                st.caption(
                    f"Held-out Real Student Responses ({real_val['count']} samples) — "
                    f"Gradient Boosting Tier Acc: {gb_real.get('tier_accuracy', 0)*100:.1f}% (Within +-1 Level: {gb_real.get('within_1pt_accuracy', 0)*100:.1f}%) | "
                    f"Transformer KT Sequential Tier Acc: {kt_real.get('tier_accuracy', 0)*100:.1f}% (Within +-1 Level: {kt_real.get('within_1pt_accuracy', 0)*100:.1f}%, ROC-AUC: {kt_real.get('roc_auc', 0)*100:.1f}%)"
                )

# ==========================================
# TAB 3: INDUSTRY SKILL INTELLIGENCE
# ==========================================
with tab_skill_intel:
    st.subheader("Industry Skill Intelligence (Multi-Source Fusion)")
    st.write("Real-time skill demand pipeline combining Adzuna live job market postings and Gartner Strategic Technology Trends.")

    with st.expander("Dynamic Live Skill Mining Control Panel", expanded=False):
        st.markdown("#### Trigger Dynamic Extraction for Any AI Subject")
        st.write("Run on-demand skill extraction across live job markets and emerging tech reports for specific AI domains.")

        with st.form("live_extraction_form"):
            col_ex1, col_ex2 = st.columns(2)
            with col_ex1:
                default_q = preset_data.get("search_queries", "machine learning engineer, AI engineer")
                search_keywords = st.text_input("Job Search Queries (comma-separated)", default_q)
                results_limit = st.slider("Job Postings per Query", 2, 10, 3)
            with col_ex2:
                include_adzuna = st.checkbox("Include Adzuna Live Job Postings", value=True)
                include_gartner = st.checkbox("Include Gartner Strategic Technology Trends", value=True)

            run_extraction_btn = st.form_submit_button("Run Dynamic Skill Mining", type="primary", use_container_width=True)

        if run_extraction_btn:
            if not os.getenv("GROQ_API_KEY"):
                st.error("GROQ_API_KEY missing from .env file.")
            else:
                with st.spinner("Fetching live postings & extracting skills via Groq API..."):
                    try:
                        queries = [q.strip() for q in search_keywords.split(",") if q.strip()]
                        live_jobs = []
                        if include_adzuna:
                            for q in queries:
                                try:
                                    fetched = fetch_jobs(query=q, results_per_page=results_limit)
                                    live_jobs.extend(fetched)
                                except Exception as err:
                                    st.warning(f"Could not fetch jobs for '{q}': {err}")

                        from collections import Counter
                        live_counter = Counter()
                        live_roles_map = {}

                        for idx, job in enumerate(live_jobs):
                            t_title = job.get("title", "Unknown")
                            t_desc = job.get("description", "")
                            e_skills = extract_skills(t_title, t_desc)
                            for s in e_skills:
                                live_counter[s] += 1
                                live_roles_map.setdefault(s, set()).add(t_title)

                        new_report = build_demand_report(
                            skill_counter=live_counter,
                            skill_to_roles=live_roles_map,
                            total_jobs=len(live_jobs),
                            include_gartner=include_gartner
                        )

                        with open("industry_skill_demand.json", "w") as f:
                            json.dump(new_report, f, indent=2)

                        st.session_state["industry_live_data"] = new_report
                        industry_skill_data = new_report
                        st.success(f"Dynamic extraction complete. Analyzed {len(live_jobs)} jobs and fused Gartner strategic trends.")
                    except Exception as ex:
                        st.error(f"Dynamic skill extraction failed: {ex}")

    st.divider()

    if not industry_skill_data:
        st.warning("No industry skill demand data found. Please use the control panel above to run live skill mining.")
    else:
        skills_list = industry_skill_data.get("skills_ranked", [])
        total_jobs = industry_skill_data.get("total_jobs_analyzed", 0)
        gartner_count = industry_skill_data.get("gartner_trends_integrated", len(get_gartner_tech_trends()))

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Data Pipeline", "Adzuna + Gartner")
        m_col2.metric("Jobs Analyzed", total_jobs)
        m_col3.metric("Gartner Trends Fused", gartner_count)
        if skills_list:
            m_col4.metric("Top In-Demand Skill", skills_list[0]["skill_name"], f"Score: {skills_list[0]['demand_score']}")

        st.divider()

        if skills_list:
            df_skills = pd.DataFrame(skills_list)

            st.markdown("### Fused Skill Demand Ranking (Adzuna Frequency + Gartner Strategic Weight)")
            top_n = st.slider("Select number of top skills to display", 5, len(df_skills), 15)

            df_top = df_skills.head(top_n)

            st.bar_chart(
                data=df_top,
                x="skill_name",
                y="demand_score",
                color="#1E40AF",
                use_container_width=True,
            )

            st.markdown("### Multi-Source Skill Taxonomy Table")
            search_query = st.text_input("Search for a skill (e.g., Agentic AI, RAG, Python, MLOps, Computer Vision)", "")

            if search_query:
                df_filtered = df_skills[df_skills["skill_name"].str.contains(search_query, case=False, na=False)]
            else:
                df_filtered = df_skills

            st.dataframe(
                df_filtered[["skill_name", "demand_score", "source", "category", "frequency", "seen_in_roles"]],
                column_config={
                    "skill_name": "Skill Name",
                    "demand_score": st.column_config.ProgressColumn("Fused Demand Score (0-1)", min_value=0, max_value=1),
                    "source": "Data Source",
                    "category": "Skill Category / Impact",
                    "frequency": "Job Posting Frequency",
                    "seen_in_roles": "Associated Job Roles",
                },
                use_container_width=True,
            )

# ==========================================
# TAB 4: OVERVIEW & ARCHITECTURE
# ==========================================
with tab_overview:
    st.subheader("Project Problem Statement & Architecture")
    st.write("""
    Designing an effective curriculum is a complex and time-consuming manual process. As technology rapidly evolves,
    academic syllabi often fall behind industry needs. This system integrates **Learner Proficiency Estimation**
    (trained on 90,029 survey responses across AI/ML and NLP), **Industry Skill Intelligence** (Adzuna + Gartner Reports),
    and **Curriculum Synthesis** (Groq LLM Acceleration) to automatically generate structured, learner-adaptive, and job-aligned curricula.
    """)

    st.markdown("### Core Component Architecture")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="card">
            <h4>Learner Proficiency Estimation</h4>
            <b>Knowledge Tracing & Feature Engineering</b>
            <p>Trained on AI/ML (40,018) and NLP (50,011) learner surveys using PyTorch Transformer Knowledge Tracing, HistGradientBoosting, and Random Forest to output a normalized skill mastery vector.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <h4>Industry Skill Intelligence</h4>
            <b>Job Market & Gartner Mining</b>
            <p>Fetches real-time job postings via Adzuna API and strategic trends from Gartner reports, extracting and ranking skills using Groq LLM.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="card">
            <h4>Curriculum Synthesis Engine</h4>
            <b>LLM Syllabus Generator</b>
            <p>Fuses the learner skill mastery vector with industry skill demand via Groq LLM (GPT-OSS-120B) to generate weekly modules, outcomes, resources, and capstone projects in JSON.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("Current Progress: All three core modules — Learner Proficiency Estimation, Industry Skill Intelligence, and Curriculum Synthesis Engine — are trained, integrated, and operational.")

# ==========================================
# TAB 5: EXPORT & DOWNLOAD
# ==========================================
with tab_export:
    st.subheader("Export & Download Curriculum")

    if "generated_curriculum" not in st.session_state or not st.session_state["generated_curriculum"]:
        st.info("No curriculum generated yet. Please use Tab 1 ('Curriculum Generator') to generate a curriculum first.")
    else:
        curr_data = st.session_state["generated_curriculum"]

        col_d1, col_d2 = st.columns(2)

        json_str = json.dumps(curr_data, indent=2)
        md_str = convert_curriculum_to_markdown(curr_data)

        with col_d1:
            st.markdown("### Download as JSON")
            st.download_button(
                label="Download JSON File",
                data=json_str,
                file_name=f"{curr_data.get('course_title', 'curriculum').lower().replace(' ', '_')}.json",
                mime="application/json",
                use_container_width=True,
            )
            st.json(curr_data, expanded=False)

        with col_d2:
            st.markdown("### Download as Markdown Syllabus")
            st.download_button(
                label="Download Markdown (.md) File",
                data=md_str,
                file_name=f"{curr_data.get('course_title', 'curriculum').lower().replace(' ', '_')}.md",
                mime="text/markdown",
                use_container_width=True,
            )
            st.markdown("```markdown\n" + md_str[:1500] + "\n...\n```")
