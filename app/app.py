"""Streamlit web interface for the Group 11 Amharic Spell Checker."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure the project root is importable when launched with `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.context.language_model import train_language_model
from src.integration import (
    DEMO_CORPUS_SENTENCES,
    DEMO_DICTIONARY,
    SAMPLE_INPUTS,
    SpellCheckerService,
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Ethiopic:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans Ethiopic', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 920px !important;
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
}

.app-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    margin: 0;
    line-height: 1.25;
}

.app-subtitle {
    font-size: 0.94rem;
    opacity: 0.72;
    margin: 0.25rem 0 1.4rem 0;
}

.stTextArea textarea {
    font-family: 'Noto Sans Ethiopic', 'Inter', sans-serif !important;
    font-size: 1.08rem !important;
    line-height: 1.65 !important;
    border-radius: 10px !important;
}

/* Hide Streamlit Deploy button while keeping the 3-dots menu */
[data-testid="stAppDeployButton"], .stAppDeployButton {
    display: none !important;
}

.review-surface {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    font-family: 'Noto Sans Ethiopic', 'Inter', sans-serif;
    font-size: 1.12rem;
    line-height: 1.95;
    margin: 0.4rem 0 1rem 0;
}

.err-token {
    border-bottom: 2px solid #e11d48;
    background: rgba(225, 29, 72, 0.12);
    border-radius: 4px;
    padding: 0.04rem 0.3rem;
    font-weight: 500;
}

.section-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.65;
    margin: 1rem 0 0.35rem 0;
}
</style>
"""


@st.cache_resource
def _load_default_service(max_distance: int, top_k: int) -> SpellCheckerService:
    """Load the default integrated service using project files when available."""
    return SpellCheckerService(max_distance=max_distance, top_k=top_k)


@st.cache_resource
def _load_demo_service(max_distance: int, top_k: int) -> SpellCheckerService:
    """Create a demo service using the built-in sample dictionary and bigram model."""
    demo_lm = train_language_model(DEMO_CORPUS_SENTENCES, n=2)
    return SpellCheckerService(
        dictionary=DEMO_DICTIONARY,
        language_model=demo_lm,
        max_distance=max_distance,
        top_k=top_k,
    )


def _render_highlighted_text(results: list[dict]) -> None:
    """Render checked text with flagged words cleanly underlined."""
    parts: list[str] = []
    for item in results:
        word = html.escape(item["original_word"])
        if item.get("is_suspicious"):
            top_1 = item.get("top_1")
            title = f"Suggestion: {top_1}" if top_1 else "No close match"
            parts.append(f'<span class="err-token" title="{html.escape(title)}">{word}</span>')
        else:
            parts.append(word)
    st.markdown(f'<div class="review-surface">{" ".join(parts)}</div>', unsafe_allow_html=True)


def _build_suggestions_df(suspicious: list[dict]) -> pd.DataFrame:
    """Build a concise suggestions table for flagged words."""
    rows: list[dict] = []
    for item in suspicious:
        suggestions = item.get("top_3") or item.get("candidates") or []
        top_1 = item.get("top_1")
        rows.append(
            {
                "Flagged Word": item["original_word"],
                "Best Suggestion": top_1 or "—",
                "All Suggestions": ", ".join(suggestions) if suggestions else "—",
            }
        )
    return pd.DataFrame(rows)


def _render_single_mode(response: dict, key_prefix: str) -> None:
    """Render a clean, minimal result view for one spell-checking method."""
    suspicious = response["suspicious_words"]
    total = response.get("total_words", len(response["results"]))

    st.caption(f"{total} words checked · {len(suspicious)} flagged")
    _render_highlighted_text(response["results"])

    if not suspicious:
        st.success("No spelling errors detected.")
        return

    st.markdown('<div class="section-label">Suggestions</div>', unsafe_allow_html=True)
    st.dataframe(_build_suggestions_df(suspicious), width="stretch", hide_index=True)

    corrected_tokens = [
        item.get("top_1") or item["original_word"]
        if item.get("is_suspicious")
        else item["original_word"]
        for item in response["results"]
    ]
    corrected_text = " ".join(corrected_tokens)

    with st.expander("Corrected text & download"):
        st.text_area(
            "Corrected text",
            value=corrected_text,
            height=90,
            label_visibility="collapsed",
            key=f"{key_prefix}_corrected",
        )
        st.download_button(
            label="Download .txt",
            data=corrected_text,
            file_name="corrected_amharic.txt",
            mime="text/plain",
            key=f"{key_prefix}_download",
        )


def _render_compare_mode(comparison: dict) -> None:
    """Render a clean side-by-side comparison of Baseline and Improved."""
    base_res = comparison["baseline"]
    imp_res = comparison["improved"]
    total = base_res.get("total_words", len(base_res["results"]))

    st.caption(
        f"{total} words checked · Baseline flagged {len(base_res['suspicious_words'])} · "
        f"Improved flagged {len(imp_res['suspicious_words'])}"
    )
    _render_highlighted_text(imp_res["results"])

    if not base_res["suspicious_words"] and not imp_res["suspicious_words"]:
        st.success("Both methods found no spelling errors.")
        return

    st.markdown('<div class="section-label">Baseline vs. Improved</div>', unsafe_allow_html=True)
    rows: list[dict] = []
    for b_item, i_item in zip(base_res["results"], imp_res["results"], strict=False):
        if not b_item.get("is_suspicious") and not i_item.get("is_suspicious"):
            continue
        rows.append(
            {
                "Flagged Word": b_item["original_word"],
                "Baseline Top-1": b_item.get("top_1") or "—",
                "Improved Top-1": i_item.get("top_1") or "—",
                "Baseline Top-3": ", ".join(b_item.get("top_3") or []) or "—",
                "Improved Top-3": ", ".join(i_item.get("top_3") or []) or "—",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    corrected_tokens = [
        item.get("top_1") or item["original_word"]
        if item.get("is_suspicious")
        else item["original_word"]
        for item in imp_res["results"]
    ]
    corrected_text = " ".join(corrected_tokens)

    with st.expander("Corrected text (Improved) & download"):
        st.text_area(
            "Corrected text",
            value=corrected_text,
            height=90,
            label_visibility="collapsed",
            key="cmp_corrected",
        )
        st.download_button(
            label="Download .txt",
            data=corrected_text,
            file_name="corrected_amharic.txt",
            mime="text/plain",
            key="cmp_download",
        )


def _render_sidebar(default_status: dict) -> tuple[SpellCheckerService, bool]:
    """Render a minimal sidebar with settings and live status."""
    with st.sidebar:
        st.subheader("Settings")
        max_distance = st.slider("Max edit distance", min_value=1, max_value=3, value=2)
        top_k = st.slider("Suggestions per word", min_value=1, max_value=5, value=3)

        if default_status["dictionary_loaded"]:
            service = _load_default_service(max_distance, top_k)
            is_demo_active = False
        else:
            service = _load_demo_service(max_distance, top_k)
            is_demo_active = True

        status = service.get_system_status()
        st.divider()
        st.subheader("Status")
        dict_text = (
            f"{status['dictionary_size']:,} words"
            if status["dictionary_loaded"]
            else "Not loaded"
        )
        rules_text = (
            f"{status['homophone_group_count']} families"
            if status["homophone_rules_loaded"]
            else "Not loaded"
        )
        lm_text = (
            f"{status['language_model_order']}-gram"
            if status["language_model_loaded"]
            else "Not loaded"
        )
        st.caption(f"Dictionary: {dict_text}")
        st.caption(f"Homophones: {rules_text}")
        st.caption(f"Language model: {lm_text}")

    return service, is_demo_active


def main() -> None:
    """Render the Streamlit interface for Amharic spell checking."""
    st.set_page_config(
        page_title="Amharic Spell Checker",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    default_probe = _load_default_service(max_distance=2, top_k=3)
    service, is_demo_active = _render_sidebar(default_probe.get_system_status())

    st.markdown('<h1 class="app-title">Amharic Spell Checker</h1>', unsafe_allow_html=True)
    subtitle = "Homophone-aware and context-ranked spelling correction"
    if is_demo_active:
        subtitle += " · Sample dictionary active"
    st.markdown(f'<p class="app-subtitle">{subtitle}</p>', unsafe_allow_html=True)

    if "input_text" not in st.session_state:
        st.session_state["input_text"] = ""

    def _apply_sample() -> None:
        choice = st.session_state.get("sample_picker")
        if choice in SAMPLE_INPUTS:
            st.session_state["input_text"] = SAMPLE_INPUTS[choice]

    def _clear_input() -> None:
        st.session_state["input_text"] = ""
        st.session_state["has_checked"] = False
        st.session_state["last_text"] = ""
        st.session_state["sample_picker"] = "Load sample sentence..."

    mode_col, sample_col = st.columns([1.2, 1.0])
    with mode_col:
        method = st.segmented_control(
            "Method",
            options=["Baseline", "Improved", "Compare"],
            default="Compare",
            label_visibility="collapsed",
        ) or "Compare"
    with sample_col:
        st.selectbox(
            "Load sample",
            options=["Load sample sentence...", *SAMPLE_INPUTS.keys()],
            index=0,
            key="sample_picker",
            label_visibility="collapsed",
            on_change=_apply_sample,
        )

    user_text = st.text_area(
        "Amharic text",
        height=140,
        placeholder="እዚህ የአማርኛ ጽሑፍ ያስገቡ...",
        label_visibility="collapsed",
        key="input_text",
    )

    check_col, clear_col, _ = st.columns([1.0, 0.7, 2.3])
    check_clicked = check_col.button("Check Spelling", type="primary", use_container_width=True)
    clear_col.button("Clear", use_container_width=True, on_click=_clear_input)

    if check_clicked:
        st.session_state["has_checked"] = True
        st.session_state["last_text"] = user_text

    if not st.session_state.get("has_checked"):
        return

    text_to_check = st.session_state.get("last_text", user_text)
    if not text_to_check.strip():
        st.warning("Please enter Amharic text first.")
        return

    st.divider()

    if method == "Compare":
        comparison = service.compare_methods(text_to_check)
        _render_compare_mode(comparison)
    else:
        method_key = "baseline" if method == "Baseline" else "improved"
        response = service.check_text(text_to_check, method=method_key)
        _render_single_mode(response, key_prefix=method_key)


if __name__ == "__main__":
    main()
