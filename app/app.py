"""Streamlit web interface for the Group 11 Amharic Spell Checker.

Owner: Ekram Abdu (Student ID: UGR/30448/15)
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure the project root is importable when launched with `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.integration import SpellCheckerService


def main() -> None:
    """Render the Streamlit interface for Amharic spell checking."""
    st.set_page_config(
        page_title="Amharic Spell Checker - Group 11",
        layout="centered",
    )

    st.title("Amharic Spell Checker and Homophone-Aware Correction")
    st.write(
        "Enter Amharic text below to detect potential spelling errors and view "
        "correction suggestions. You can compare the dictionary-based **Baseline** "
        "method against the **Improved** context-aware and homophone-aware method."
    )

    service = SpellCheckerService()

    method_label = st.radio(
        "Select Correction Method",
        options=("Baseline (Dictionary + Edit Distance)", "Improved (Context + Homophone-Aware)"),
        horizontal=True,
    )
    method_key = "baseline" if method_label.startswith("Baseline") else "improved"

    user_text = st.text_area(
        "Amharic Input Text",
        height=180,
        placeholder="እዚህ የአማርኛ ጽሑፍ ያስገቡ...",
    )

    if st.button("Check Spelling", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some Amharic text before checking spelling.")
            return

        response = service.check_text(user_text, method=method_key)

        if not response["dictionary_loaded"]:
            st.info(
                "Development status: The 30,000-word Amharic frequency dictionary "
                "(`data/processed/frequency_dictionary.json`) has not been generated yet. "
                "Once Member 1 builds the processed dictionary and Member 4 connects the "
                "trained language model, live spelling suggestions will appear here."
            )
            with st.expander("Tokenization preview (ready)"):
                tokens = [item["original_word"] for item in response["results"]]
                st.write(tokens)
            return

        suspicious = response["suspicious_words"]
        st.subheader("Results")

        if not suspicious:
            st.success("No suspicious words were found in the entered text.")
            return

        st.write(
            f"Found **{len(suspicious)}** suspicious word(s). "
            "Review the suggested corrections below and choose the best fit:"
        )
        for item in suspicious:
            word = item["original_word"]
            suggestions = item.get("top_3") or item.get("candidates") or []
            if suggestions:
                st.markdown(f"- **{word}** -> Suggestions: {', '.join(suggestions)}")
            else:
                st.markdown(f"- **{word}** -> *No close dictionary suggestions found*")


if __name__ == "__main__":
    main()
