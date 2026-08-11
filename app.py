import streamlit as st
from nlp_engine import analyze_clause

st.set_page_config(
    page_title="AI Legal Clause Risk Analyzer",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ AI Legal Clause Risk Analyzer")
st.caption("NLP-only, rule-based legal clause screening and explanation tool")

st.info(
    "Educational project only: this tool flags linguistic risk indicators. "
    "It does not provide legal advice or replace review by a qualified lawyer."
)

sample = """The Company may terminate this agreement at any time without notice.
The Contractor shall indemnify and hold harmless the Company from any and all
claims, losses, damages and expenses. The Contractor shall assign all
intellectual property created during the engagement to the Company.
The Company may share personal data with third parties."""

text = st.text_area(
    "Paste a legal clause or contract section",
    value="",
    height=260,
    placeholder="Example: The Company may terminate this agreement at any time without notice...",
)

col1, col2 = st.columns([1, 1])
with col1:
    analyze = st.button("Analyze Clause", type="primary", use_container_width=True)
with col2:
    load_sample = st.button("Load Sample Clause", use_container_width=True)

if load_sample:
    st.session_state["sample_text"] = sample
    st.rerun()

if "sample_text" in st.session_state and not text:
    text = st.session_state["sample_text"]

if analyze:
    result = analyze_clause(text)

    if "error" in result:
        st.error(result["error"])
        st.stop()

    st.subheader("1. Risk Prediction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk Level", result["risk_level"])
    c2.metric("Risk Score", result["risk_score"])
    c3.metric("Tokens", result["token_count"])

    if result["risk_level"] == "HIGH":
        st.error("High linguistic risk indicators detected.")
    elif result["risk_level"] == "MEDIUM":
        st.warning("Moderate linguistic risk indicators detected.")
    else:
        st.success("Low linguistic risk indicators detected.")

    st.subheader("2. Detected Risk Categories")
    if result["categories"]:
        for item in result["categories"]:
            with st.expander(
                f"{item['category']} | Score: {item['score']}"
            ):
                st.write("Matched terms:", ", ".join(item["matched_terms"]))
                st.write("Why it was flagged:", item["explanation"])
    else:
        st.write("No configured risk patterns were detected.")

    st.subheader("3. Flagged Sentences")
    if result["flagged_sentences"]:
        for item in result["flagged_sentences"]:
            st.warning(item["sentence"])
            st.caption("Categories: " + ", ".join(item["categories"]))
    else:
        st.write("No sentence-level risk indicators were found.")

    st.subheader("4. NLP Processing")
    p1, p2, p3 = st.columns(3)
    p1.metric("Original Tokens", result["token_count"])
    p2.metric("After Stopword Removal", result["filtered_token_count"])
    p3.metric("Protective Terms", result["protective_terms_found"])

    with st.expander("Normalized text"):
        st.write(result["normalized_text"])

    with st.expander("Top keywords"):
        st.write(result["top_keywords"])

    with st.expander("Stemmed tokens"):
        st.write(result["stemmed_tokens"])

    st.subheader("5. Extracted Entities / Numeric Expressions")
    st.json(result["entities"])

    st.subheader("6. Method Used")
    st.write(result["method"])

st.markdown("---")
st.markdown(
    "**Pipeline:** Input → Cleaning → Sentence Segmentation → Tokenization → "
    "Stopword Removal → Stemming → Pattern/Keyword Matching → Risk Scoring → "
    "Category Detection → Explanation"
)
