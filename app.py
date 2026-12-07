import streamlit as st
import os
import re
import io
import zipfile
import fitz  # PyMuPDF
import docx
import spacy
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")

nlp = load_nlp()

# Broad Skills DB (Tech + Business + Tools)
SKILLS_DB = {
    "python", "java", "c++", "c", "c#", "sql", "mysql", "postgresql", "mongodb", "oracle",
    "machine learning", "deep learning", "nlp", "computer vision", "generative ai", "llm",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "opencv",
    "streamlit", "flask", "fastapi", "django", "react", "angular", "vue", "node.js",
    "javascript", "typescript", "html", "css", "tailwind", "bootstrap",
    "aws", "azure", "gcp", "docker", "kubernetes", "git", "github", "linux", "ci/cd",
    "excel", "advanced excel", "power bi", "tableau", "data analysis", "rest api",
    "sap", "tally", "erp", "crm", "salesforce", "autocad", "solidworks", "matlab",
    "figma", "ui/ux", "photoshop", "digital marketing", "seo", "content writing",
    "project management", "agile", "scrum", "jira", "communication", "leadership"
}

# Synonyms / Short-forms mapping
SKILL_ALIASES = {
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "js": "javascript",
    "ts": "typescript",
    "nodejs": "node.js",
    "reactjs": "react",
    "powerbi": "power bi",
    "sklearn": "scikit-learn",
    "cv": "computer vision",
    "genai": "generative ai",
}

EDUCATION_KEYWORDS = [
    "b.e", "b.tech", "m.tech", "b.sc", "m.sc", "bca", "mca", "mba", "b.com", "m.com",
    "bachelor", "master", "phd", "diploma", "engineering", "information technology",
    "computer science", "artificial intelligence", "data science"
]

def normalize_text(text):
    text = text.lower()
    for alias, full_form in SKILL_ALIASES.items():
        text = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", full_form, text)
    return text

def extract_skills(text):
    norm = normalize_text(text)
    found = []
    for skill in SKILLS_DB:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, norm):
            found.append(skill)
    return sorted(set(found))

def extract_text_from_bytes(file_bytes, filename):
    ext = os.path.splitext(filename)[1].lower()
    text = ""
    try:
        if ext == ".pdf":
            with fitz.open(stream=file_bytes, filetype="pdf") as doc:
                text = "\n".join([page.get_text() for page in doc])
        elif ext == ".docx":
            doc = docx.Document(io.BytesIO(file_bytes))
            text = "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        return "", str(e)
    return text.strip(), None

def parse_resume_offline(file_bytes, filename):
    text, err = extract_text_from_bytes(file_bytes, filename)
    if err or not text:
        return {
            "filename": os.path.basename(filename),
            "name": "",
            "email": "",
            "phone": "",
            "linkedin": "",
            "skills": "",
            "education": "",
            "experience_mentions": "",
            "raw_text": "",
            "status": f"Failed/Scanned ({err or 'Empty text'})"
        }

    email = re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    phone = re.findall(r"(?:\+91[\-\s]?)?[6-9]\d{9}", text)
    linkedin = re.findall(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[a-zA-Z0-9_-]+", text, re.IGNORECASE)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    top_text = "\n".join(lines[:6])
    doc = nlp(top_text)
    names = [ent.text.strip() for ent in doc.ents if ent.label_ == "PERSON"]
    name = names[0] if names else (lines[0] if lines else "")

    found_skills = extract_skills(text)

    edu_lines = [
        line for line in lines
        if any(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", line.lower()) for k in EDUCATION_KEYWORDS)
    ]

    exp = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", text.lower())

    return {
        "filename": os.path.basename(filename),
        "name": name,
        "email": email[0] if email else "",
        "phone": phone[0] if phone else "",
        "linkedin": linkedin[0] if linkedin else "",
        "skills": ", ".join(found_skills),
        "education": " | ".join(edu_lines[:2]),
        "experience_mentions": ", ".join(exp[:2]),
        "raw_text": normalize_text(text),
        "status": "Success"
    }

def compute_jd_scores(df, jd_text, skill_weight=0.7):
    norm_jd = normalize_text(jd_text)
    jd_skills = set(extract_skills(norm_jd))

    # Extract top 15 distinctive JD keywords via TF-IDF so even non-DB words match
    valid_texts = df["raw_text"].fillna("").tolist()
    corpus = [norm_jd] + valid_texts
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    cos_sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    feature_names = vectorizer.get_feature_names_out()
    jd_vec = tfidf_matrix[0].toarray().flatten()
    top_indices = jd_vec.argsort()[-15:][::-1]
    jd_top_terms = {feature_names[i] for i in top_indices if jd_vec[i] > 0}

    tfidf_weight = 1.0 - skill_weight
    match_scores, skill_pcts, tfidf_pcts, matched_lists = [], [], [], []

    for idx, row in df.iterrows():
        if row["status"] != "Success":
            match_scores.append(0.0)
            skill_pcts.append(0.0)
            tfidf_pcts.append(0.0)
            matched_lists.append("")
            continue

        cand_skills = set(s.strip() for s in row["skills"].split(",") if s.strip())
        resume_text = row["raw_text"]

        if jd_skills:
            overlap = sorted(jd_skills.intersection(cand_skills))
            skill_ratio = len(overlap) / len(jd_skills)
        else:
            # Fallback: match against top extracted JD terms directly in resume text
            overlap = sorted([t for t in jd_top_terms if re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", resume_text)])
            skill_ratio = len(overlap) / len(jd_top_terms) if jd_top_terms else 0.0

        # Boost raw cosine similarity slightly (typical raw TF-IDF similarity is 0.05 - 0.45)
        scaled_tfidf = min(float(cos_sims[idx]) * 2.0, 1.0)
        final_score = ((skill_weight * skill_ratio) + (tfidf_weight * scaled_tfidf)) * 100

        match_scores.append(round(final_score, 1))
        skill_pcts.append(round(skill_ratio * 100, 1))
        tfidf_pcts.append(round(scaled_tfidf * 100, 1))
        matched_lists.append(", ".join(overlap))

    out = df.copy()
    out["match_score_%"] = match_scores
    out["skill_overlap_%"] = skill_pcts
    out["context_sim_%"] = tfidf_pcts
    out["matched_jd_terms"] = matched_lists

    out = out.sort_values(by="match_score_%", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out, sorted(jd_skills) if jd_skills else sorted(jd_top_terms)

# --- Streamlit UI ---
st.set_page_config(page_title="Offline Bulk Resume Ranker", layout="wide")
st.title("📝 Offline Bulk Resume Parser & JD Ranker")

uploaded_zip = st.file_uploader("1. Upload ZIP file containing resumes (PDF / DOCX)", type=["zip"])

if uploaded_zip:
    if st.button("🚀 Parse Resumes"):
        with zipfile.ZipFile(uploaded_zip, "r") as z:
            valid_files = [
                f for f in z.namelist()
                if f.lower().endswith((".pdf", ".docx"))
                and not f.startswith("__MACOSX")
                and not os.path.basename(f).startswith(".")
            ]
            results = []
            progress = st.progress(0)
            for idx, file_name in enumerate(valid_files):
                with z.open(file_name) as f:
                    results.append(parse_resume_offline(f.read(), file_name))
                progress.progress((idx + 1) / len(valid_files))

            # Store in session_state so filtering NEVER resets the page
            st.session_state["parsed_df"] = pd.DataFrame(results)
            st.success(f"Parsed {len(results)} resumes! Now use JD Ranker or Skill Filters below.")

# --- Interactive JD Ranking & Filtering (Runs smoothly from session_state) ---
if "parsed_df" in st.session_state:
    base_df = st.session_state["parsed_df"].copy()

    st.divider()
    st.subheader("🎯 Job Description (JD) Ranking")
    col_jd, col_wt = st.columns([3, 1])
    with col_jd:
        jd_input = st.text_area(
            "Paste Job Description here:",
            height=120,
            placeholder="Paste full JD text here... Ranking updates automatically without re-parsing!"
        )
    with col_wt:
        skill_weight = st.slider("Skill Weight vs Context", 0.0, 1.0, 0.7, 0.1)

    if jd_input.strip():
        working_df, detected_terms = compute_jd_scores(base_df, jd_input.strip(), skill_weight)
        st.caption(f"**Detected JD Keywords:** {', '.join(detected_terms)}")
        display_cols = [
            "rank", "match_score_%", "skill_overlap_%", "context_sim_%",
            "name", "matched_jd_terms", "skills", "experience_mentions",
            "education", "email", "phone", "linkedin", "filename", "status"
        ]
    else:
        working_df = base_df
        display_cols = [
            "name", "skills", "experience_mentions", "education",
            "email", "phone", "linkedin", "filename", "status"
        ]

    st.subheader("🔍 Filter Candidates")
    f1, f2, f3, f4 = st.columns([2, 1, 2, 1])

    # Collect all unique extracted skills across resumes for dropdown
    all_extracted_skills = sorted({
        s.strip()
        for row in working_df["skills"].dropna()
        for s in row.split(",")
        if s.strip()
    })

    with f1:
        selected_skills = st.multiselect("Select Skills:", options=all_extracted_skills)
    with f2:
        match_mode = st.radio("Match Mode:", ["ANY (OR)", "ALL (AND)"], horizontal=True)
    with f3:
        custom_keyword = st.text_input("Search Any Word in Resume (e.g., Nashik, TCS, internship):")
    with f4:
        min_score = st.number_input("Min Match Score (%):", 0.0, 100.0, 0.0, 5.0)

    filtered_df = working_df.copy()

    # 1. Multi-skill filter
    if selected_skills:
        def skill_match(skill_str):
            cand_set = {s.strip() for s in str(skill_str).split(",") if s.strip()}
            if match_mode == "ALL (AND)":
                return set(selected_skills).issubset(cand_set)
            return bool(set(selected_skills).intersection(cand_set))

        filtered_df = filtered_df[filtered_df["skills"].apply(skill_match)]

    # 2. Full-text custom keyword search (searches entire resume text, not just SKILLS_DB)
    if custom_keyword.strip():
        kw = custom_keyword.strip().lower()
        filtered_df = filtered_df[filtered_df["raw_text"].str.contains(re.escape(kw), na=False)]

    # 3. Minimum score filter
    if "match_score_%" in filtered_df.columns and min_score > 0:
        filtered_df = filtered_df[filtered_df["match_score_%"] >= min_score]

    # Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Showing Candidates", f"{len(filtered_df)} / {len(working_df)}")
    m2.metric("Successfully Parsed", len(working_df[working_df["status"] == "Success"]))
    if "match_score_%" in filtered_df.columns and len(filtered_df) > 0:
        m3.metric("Top Filtered Score", f"{filtered_df['match_score_%'].max()}%")

    final_view = filtered_df[[c for c in display_cols if c in filtered_df.columns]]
    st.dataframe(final_view, use_container_width=True)

    # Export
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download Filtered CSV",
            final_view.to_csv(index=False).encode("utf-8"),
            "filtered_resumes.csv",
            "text/csv"
        )
    with c2:
        buf = io.BytesIO()
        final_view.to_excel(buf, index=False)
        st.download_button(
            "⬇️ Download Filtered Excel (.xlsx)",
            buf.getvalue(),
            "filtered_resumes.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )