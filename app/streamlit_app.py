"""Streamlit frontend for the Multimodal Product Review Intelligence System.

Two tabs:
    * Analyze a review - text + optional photos -> predictions,
      confidence, photo checks and an LLM explanation.
    * Dashboard        - portfolio numbers, executive summary and the
      reviews that need attention, read from the review database.

All work is done by the FastAPI backend; this file only displays
results. On Streamlit Community Cloud there is no separate server, so
start_backend() downloads the trained models from the Hugging Face model
repository (MODEL_REPO secret) and runs FastAPI in a background thread
of this same app. Set API_URL to use an already-running backend instead.
"""

import os
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 120
LOCAL_API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Review Intelligence", page_icon="🔍",
                   layout="wide")


def secret(name, default=None):
    """Read a setting from Streamlit secrets, then environment variables."""
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:  # No secrets file (e.g. running locally).
        return os.environ.get(name, default)


def backend_ready(url):
    try:
        health = requests.get(f"{url}/health", timeout=3).json()
        return health["models_loaded"] or bool(health["error"])
    except (requests.RequestException, ValueError, KeyError):
        return False


@st.cache_resource(show_spinner="Starting the analysis service "
                                "(the first visit takes 1-3 minutes)...")
def start_backend():
    """Download the models once and run FastAPI in a background thread."""
    if backend_ready(LOCAL_API):
        return LOCAL_API
    if not os.environ.get("MODEL_DIR"):
        repo = secret("MODEL_REPO")
        if not repo:
            raise RuntimeError("The MODEL_REPO secret is not set.")
        from huggingface_hub import snapshot_download
        os.environ["MODEL_DIR"] = snapshot_download(
            repo, local_dir=str(ROOT / "models_cache"))
    key = secret("GEMINI_API_KEY")
    if key:
        os.environ["GEMINI_API_KEY"] = key
    sys.path.insert(0, str(ROOT))
    import uvicorn
    from api.main import app
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1",
                                           port=8000, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(300):  # Wait up to 5 minutes for the models to load.
        if backend_ready(LOCAL_API):
            break
        time.sleep(1)
    return LOCAL_API


API_URL = os.environ.get("API_URL")
if not API_URL:
    try:
        API_URL = start_backend()
    except Exception as error:
        st.error(f"Could not start the analysis service: {error}")
        st.stop()


def api_get(path, **params):
    """GET from the backend; returns (json, error message)."""
    try:
        response = requests.get(f"{API_URL}{path}", params=params,
                                timeout=TIMEOUT)
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as error:
        return None, f"Backend request failed: {error}"


def share_chart(title, shares):
    """Bar chart of a {label: share} dictionary, in percent."""
    st.markdown(f"**{title}**")
    frame = pd.DataFrame({"share (%)": {k: round(v * 100, 1)
                                        for k, v in shares.items()}})
    st.bar_chart(frame, horizontal=True)


# --------------------------------------------------------------------------
# Header and backend status.
# --------------------------------------------------------------------------

st.title("🔍 Multimodal Product Review Intelligence")
st.caption("Cell Phones & Accessories · text + photo analysis · "
           "DistilRoBERTa, CLIP and Gemini (no RAG)")

health, error = api_get("/health")
if error or not health or not health.get("models_loaded"):
    st.error("The analysis service is starting or unavailable. "
             "Please refresh in a minute.")
    if health and health.get("error"):
        st.caption(health["error"])
    st.stop()

tab_analyze, tab_dashboard = st.tabs(["Analyze a review", "Dashboard"])

# --------------------------------------------------------------------------
# Tab 1: analyse one review.
# --------------------------------------------------------------------------

with tab_analyze:
    examples, _ = api_get("/examples", n=6)
    options = ["(write your own)"] + [
        f"{e['rating']}★ · {e['clean_text'][:70]}..."
        for e in (examples or {}).get("examples", [])]
    choice = st.selectbox("Start from a test-set example", options)
    preset = ""
    preset_rating = "Unknown"
    if choice != options[0]:
        example = examples["examples"][options.index(choice) - 1]
        preset, preset_rating = example["clean_text"], example["rating"]

    with st.form("review_form"):
        text = st.text_area("Review text", value=preset, height=150,
                            placeholder="e.g. The case cracked after one "
                                        "week and I want a refund.")
        col_a, col_b, col_c = st.columns(3)
        ratings = ["Unknown", 1, 2, 3, 4, 5]
        rating = col_a.selectbox("Star rating", ratings,
                                 index=ratings.index(preset_rating))
        customer = col_b.file_uploader("Customer photo (optional)",
                                       type=["jpg", "jpeg", "png", "webp"])
        catalog = col_c.file_uploader("Catalog / product photo (optional)",
                                      type=["jpg", "jpeg", "png", "webp"])
        llm_on = bool(health.get("llm_available"))
        explain = st.checkbox("Add AI explanation (Gemini)", value=llm_on,
                              disabled=not llm_on)
        submitted = st.form_submit_button("Analyze", type="primary")

    if submitted and len(text.split()) < 3:
        st.error("Please enter a review of at least 3 words.")
    elif submitted:
        files = {}
        if customer:
            files["customer_image"] = (customer.name, customer.getvalue())
        if catalog:
            files["catalog_image"] = (catalog.name, catalog.getvalue())
        form = {"text": text, "explain": str(explain).lower()}
        if rating != "Unknown":
            form["rating"] = rating
        with st.spinner("Analysing..."):
            try:
                response = requests.post(f"{API_URL}/analyze", data=form,
                                         files=files or None,
                                         timeout=TIMEOUT)
            except requests.RequestException as err:
                st.error(f"Backend request failed: {err}")
                st.stop()
        if response.status_code != 200:
            detail = response.json().get("detail", response.text)
            st.error(detail if isinstance(detail, str)
                     else "Please check the review text and rating.")
            st.stop()
        r = response.json()

        for warning in r.get("warnings", []):
            st.warning(warning)
        if r["needs_human_review"]:
            st.warning("⚠️ Low model confidence: this review should be "
                       "checked by a person.")

        cols = st.columns(4)
        for col, task in zip(cols, ["sentiment", "intent", "emotion",
                                    "severity"]):
            col.metric(task.capitalize(), r[task].replace("_", " "),
                       f"{r[task + '_conf']:.0%} confidence",
                       delta_color="off")
        st.markdown("**Aspects mentioned:** " + (
            ", ".join(a.replace("_", " ") for a in r["aspects"])
            or "none detected"))

        st.subheader("Photo checks")
        if not r["has_photo"]:
            st.info("No customer photo: analysis is based on the text only.")
        else:
            p1, p2, p3 = st.columns(3)
            p1.metric("Visible defect probability",
                      f"{r['defect_prob']:.0%}")
            p2.metric("Text–photo similarity", f"{r['text_image_sim']:.2f}")
            p3.metric("Photo vs catalog similarity",
                      "n/a" if r["catalog_match_sim"] is None
                      else f"{r['catalog_match_sim']:.2f}")
            if r["photo_maybe_unrelated"]:
                st.warning("The photo may not show the product described.")

        insight = r.get("llm_insight")
        if insight:
            st.subheader("AI explanation")
            st.markdown(f"**Summary:** {insight['summary']}")
            st.markdown(f"**Why:** {insight['explanation']}")
            st.markdown(f"**Photo evidence:** "
                        f"{insight['evidence_assessment'].replace('_', ' ')}"
                        f" — {insight['evidence_reason']}")
            st.markdown(f"**Business insight:** "
                        f"{insight['business_insight']}")
            a1, a2 = st.columns(2)
            a1.metric("Recommended action",
                      insight["recommended_action"].replace("_", " "))
            a2.metric("Priority", insight["priority"])

        with st.expander("Raw model output (JSON)"):
            st.json(r)

# --------------------------------------------------------------------------
# Tab 2: dashboard.
# --------------------------------------------------------------------------

with tab_dashboard:
    stats, error = api_get("/stats")
    if error:
        st.error(error)
        st.stop()
    st.caption("Shares describe the star-balanced evaluation sample "
               "(equal reviews per star), not the real marketplace mix.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reviews analysed", f"{stats['reviews']:,}")
    m2.metric("Average rating", stats["average_rating"])
    m3.metric("Photo reviews showing a defect",
              f"{stats['photo_defect_share']:.0%}")
    m4.metric("Flagged for human review",
              f"{stats['share_needing_human_review']:.0%}")

    c1, c2 = st.columns(2)
    with c1:
        share_chart("Sentiment", stats["sentiment_share"])
        share_chart("Severity", stats["severity_share"])
    with c2:
        share_chart("Intent", stats["intent_share"])
        st.markdown("**Aspects most mentioned in negative reviews**")
        st.bar_chart(pd.DataFrame(
            {"reviews": stats["top_aspects_in_negative_reviews"]}),
            horizontal=True)

    summary, _ = api_get("/summary")
    if summary:
        s = summary["summary"]
        st.subheader("Executive summary (Gemini)")
        st.markdown(f"**{s['headline']}**")
        for finding in s["key_findings"]:
            st.markdown(f"- {finding}")
        st.markdown("**Top issues**")
        st.dataframe(pd.DataFrame(s["top_issues"]), hide_index=True,
                     width="stretch")

    st.subheader("Monitoring (this deployment)")
    monitor, _ = api_get("/metrics")
    if monitor and monitor.get("requests"):
        n1, n2, n3, n4, n5 = st.columns(5)
        n1.metric("Requests", monitor["requests"])
        n2.metric("Errors", monitor["errors"])
        n3.metric("Median latency",
                  f"{monitor.get('median_latency_ms', 0):,.0f} ms")
        n4.metric("Mean severity confidence",
                  f"{monitor.get('mean_severity_confidence', 0):.0%}")
        n5.metric("Sent to human review",
                  f"{monitor.get('human_review_rate', 0):.0%}")
        st.caption(f"Model version {monitor['model_version']} · every "
                   "request is logged with its latency and confidence.")
    else:
        st.caption("No reviews analysed yet in this session of the app.")

    st.subheader("Reviews that need attention")
    f1, f2, f3 = st.columns(3)
    severity = f1.selectbox("Severity", ["high", "medium", "low", "none",
                                         "any"])
    intent = f2.selectbox("Intent", ["any", "return_or_service",
                                     "complaint", "praise", "other"])
    only_flagged = f3.checkbox("Only low-confidence reviews")
    params = {"limit": 50}
    if severity != "any":
        params["severity"] = severity
    if intent != "any":
        params["intent"] = intent
    if only_flagged:
        params["needs_review"] = True
    listing, error = api_get("/reviews", **params)
    if listing:
        st.caption(f"{listing['count']} reviews")
        table = pd.DataFrame(listing["reviews"])
        if not table.empty:
            st.dataframe(table[["rating", "clean_text", "sentiment",
                                "intent", "severity", "aspects",
                                "defect_prob"]],
                         hide_index=True, width="stretch")
