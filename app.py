"""Streamlit demo: verify a scientific claim against the SciFact corpus.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

CONFIG_PATH = os.environ.get("SCIFACT_CONFIG", "configs/config.yaml")
LOW_CONFIDENCE = 0.6  # below this, the held-out error rate was 57% (Part 6b)
LABEL_STYLE = {
    "SUPPORT": ("✅ SUPPORTED", "#2f855a"),
    "CONTRADICT": ("❌ CONTRADICTED", "#c53030"),
    "NOT_ENOUGH_INFO": ("❔ NOT ENOUGH INFO", "#718096"),
}
EXAMPLES = {
    "Choose an example…": "",
    "Supported-style claim": "Aspirin reduces the risk of cardiovascular events.",
    "Contradiction-style claim": "Vitamin D supplementation increases the risk of falls in elderly people.",
    "Likely not enough info": "Drinking coffee cures colorectal cancer.",
    "Known failure (causal vs. correlational)": "Vitamin D supplementation reduces the risk of bone fractures.",
}

st.set_page_config(page_title="SciFact Claim Verifier", page_icon="🔬", layout="wide")


@st.cache_resource(show_spinner="Loading retriever, sentence selector and verifier…")
def load_pipeline():
    """Load the three-stage pipeline once per server process."""
    from src.inference import FactVerificationPipeline

    return FactVerificationPipeline.from_config(CONFIG_PATH)


def dir_size_mb(path: str) -> float:
    """Disk size of a local model directory in MB (0 if it is a Hub id or missing)."""
    p = Path(path)
    if not p.is_dir():
        return 0.0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def highlight_abstract(doc_id: int, sentences: List[str], evidence: List[Dict[str, Any]], candidates: List[Dict[str, Any]]) -> str:
    """HTML for one abstract: evidence sentences in green, other top candidates in yellow (with selector probability)."""
    ev_keys = {(int(e["doc_id"]), int(e["sent_idx"])) for e in evidence}
    probs = {(int(c["doc_id"]), int(c["sent_idx"])): float(c["prob"]) for c in candidates}
    parts = []
    for i, sent in enumerate(sentences):
        key, text = (doc_id, i), html.escape(sent)
        if key in ev_keys:
            parts.append(f'<mark style="background:#c6f6d5" title="selector p={probs[key]:.2f}"><b>{text}</b></mark>')
        elif key in probs:
            parts.append(f'<mark style="background:#fefcbf" title="selector p={probs[key]:.2f}">{text}</mark>')
        else:
            parts.append(text)
    return " ".join(parts)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About")
    st.markdown(
        "Three-stage scientific fact verification on **SciFact** (5,183 abstracts):\n"
        "1. **Retrieve** abstracts with `BGE-base` dense retrieval\n"
        "2. **Select** evidence sentences with a Cross-Encoder fine-tuned on SciFact rationales\n"
        "3. **Verify** with `DeBERTa-v3` NLI fine-tuned on SciFact"
    )
    st.caption(
        "Held-out test (n=300): Macro-F1 0.737 ± 0.012 over 3 seeds. "
        "The model can be confidently wrong: 47% of its errors had confidence ≥ 0.9. "
        "This is a research demo, not medical advice."
    )

st.title("🔬 Scientific Claim Verifier")
st.write("Enter a scientific claim (one sentence). The system searches 5,183 paper abstracts, picks the most relevant sentences and decides whether they support or contradict the claim.")

try:
    pipe = load_pipeline()
except Exception as exc:  # missing models / corpus
    st.error(
        f"Could not load the pipeline: {exc}\n\n"
        "Run `python data/scripts/download_assets.py` first to fetch the models and corpus."
    )
    st.stop()

example = st.selectbox("Example claims", list(EXAMPLES))
if "claim_text" not in st.session_state:
    st.session_state["claim_text"] = ""
if EXAMPLES[example] and st.session_state.get("last_example") != example:
    st.session_state["claim_text"] = EXAMPLES[example]
st.session_state["last_example"] = example

claim = st.text_area("Claim", key="claim_text", height=80, placeholder="e.g. Aspirin reduces the risk of stroke.")
run = st.button("Verify claim", type="primary")

if run:
    try:
        with st.spinner("Retrieving evidence and verifying…"):
            result = pipe.verify(claim)
    except ValueError as err:  # user input problems (empty, too short, too long)
        st.warning(str(err))
        st.stop()
    except Exception as err:  # unexpected runtime failure
        st.error(f"Something went wrong while verifying the claim: {err}")
        st.stop()

    label = result["label"]
    probs = result["probabilities"]
    text, color = LABEL_STYLE[label]
    conf = probs[label]

    col_verdict, col_probs = st.columns([1, 2])
    with col_verdict:
        st.markdown(f"<h2 style='color:{color};margin-bottom:0'>{text}</h2>", unsafe_allow_html=True)
        st.metric("Confidence", f"{conf:.1%}")
        if conf < LOW_CONFIDENCE:
            st.warning("Low confidence: on held-out data, more than half of predictions below 60% confidence were wrong.")
    with col_probs:
        st.subheader("Class probabilities")
        for lbl in ["SUPPORT", "NOT_ENOUGH_INFO", "CONTRADICT"]:
            st.progress(float(probs[lbl]), text=f"{LABEL_STYLE[lbl][0]}: {probs[lbl]:.1%}")

    st.subheader("Evidence used by the verifier")
    for i, ev in enumerate(result["evidence"], start=1):
        st.markdown(
            f"**{i}.** {html.escape(str(ev['text']))}  \n"
            f"<span style='color:#718096'>— *{html.escape(str(ev['title']))}* (doc {ev['doc_id']}, "
            f"sentence {ev['sent_idx']}, selector p = {ev['prob']:.2f})</span>",
            unsafe_allow_html=True,
        )

    st.subheader("Retrieved abstracts")
    st.caption("Green = evidence passed to the verifier · Yellow = other top-5 candidate sentences (hover for selector probability)")
    for rank, doc in enumerate(result["retrieved_docs"], start=1):
        d = int(doc["doc_id"])
        with st.expander(f"{rank}. {doc['title']}  (doc {d})", expanded=rank == 1):
            st.markdown(
                highlight_abstract(d, pipe.doc_sents[d], result["evidence"], result["candidates"]),
                unsafe_allow_html=True,
            )

    st.subheader("Performance")
    t = result["timings"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total latency", f"{t['total_ms']:.0f} ms")
    m2.metric("Retrieval", f"{t['retrieval_ms']:.0f} ms")
    m3.metric("Sentence selection", f"{t['selection_ms']:.0f} ms")
    m4.metric("Verification", f"{t['verification_ms']:.0f} ms")

    info = pipe.model_info()
    cfg = pipe.cfg
    size_rows = [
        {"Component": "Retriever (BGE-base)", "Parameters (M)": round(info["retriever_M"], 1), "Disk (MB)": "in HF cache"},
        {"Component": "Sentence selector (MiniLM CE)", "Parameters (M)": round(info["selector_M"], 1),
         "Disk (MB)": f"{dir_size_mb(cfg['selector']['path']):.1f}"},
        {"Component": "Verifier (DeBERTa-v3-base)", "Parameters (M)": round(info["verifier_M"], 1),
         "Disk (MB)": f"{dir_size_mb(cfg['verifier']['path']):.1f}"},
    ]
    st.dataframe(size_rows, hide_index=True, width="stretch")
    st.caption(f"Device: {pipe.verifier.device}")
