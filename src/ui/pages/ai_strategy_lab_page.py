from __future__ import annotations

import streamlit as st

from src.core.ai_provider import GeminiProvider
from src.core.database_manager import DatabaseManager
from src.core.instrument_specs import InstrumentRegistry
from src.strategy.screenshot_analyzer import analyze_chart_screenshot
from src.strategy.strategy_interpreter import interpret_natural_language_strategy
from src.strategy.visual_builder import explain_strategy_human


def render_ai_strategy_lab(
    db: DatabaseManager,
    registry: InstrumentRegistry,
) -> None:
    """Render Method A: AI Natural Language + TradingView Screenshot Strategy Lab."""
    st.title("AI Strategy Lab")
    st.caption(
        "Describe your strategy in plain English and/or upload a TradingView chart screenshot. "
        "Screenshots are visual idea references only — backtests always run on real historical OHLC data."
    )

    with st.expander("Gemini API Configuration (Environment / Session Key)", expanded=False):
        session_key = st.text_input(
            "Optional Session Gemini API Key (overrides GEMINI_API_KEY env var, never persisted to disk)",
            type="password",
            key="ai_lab_api_key",
        )
        prov = GeminiProvider(api_key=session_key or None)
        if prov.is_configured():
            st.success(f"Gemini API key detected (model: `{prov.config.model_name}`).")
        else:
            st.info(
                "No `GEMINI_API_KEY` detected. Natural language uses deterministic parser fallback; "
                "set `GEMINI_API_KEY` in `.env` or paste a session key above for full Gemini AI + Vision."
            )

    tab_nl, tab_img = st.tabs(["Natural Language Interpreter", "TradingView Chart Screenshot"])

    with tab_nl:
        default_sym = st.selectbox("Default Instrument", registry.list_symbols(), index=0, key="ai_nl_sym")
        nl_text = st.text_area(
            "Describe your strategy in normal language",
            value=(
                "Enter a buy trade when price sweeps the previous day's low, closes back above it "
                "and confirms bullish market structure on M5. Place stop loss below the sweep low "
                "and target 1:3 RR."
            ),
            height=110,
            key="ai_nl_text",
        )
        clarif_text = st.text_area(
            "Clarifications / Answers to AI Questions (optional)",
            placeholder="e.g., Use 1% risk per trade, 5 pips SL buffer, London and New York sessions only, max 3 trades/day.",
            height=75,
            key="ai_nl_clarif",
        )
        if st.button("Interpret Strategy", type="primary", key="ai_nl_btn"):
            try:
                draft = interpret_natural_language_strategy(
                    description=nl_text,
                    clarifications=clarif_text,
                    default_symbol=default_sym,
                    provider=prov,
                )
                st.session_state["ai_draft"] = draft
                st.session_state["ai_approved"] = False
            except Exception as exc:
                st.error(f"Interpretation error: {exc}")

    with tab_img:
        img_sym = st.selectbox("Target Instrument", registry.list_symbols(), index=0, key="ai_img_sym")
        uploaded_img = st.file_uploader(
            "Upload TradingView Chart Screenshot (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
            key="ai_img_upload",
        )
        annotations = st.text_area(
            "Explain your chart markings & annotations",
            placeholder="e.g., Blue box is 15m bullish order block after sweeping PDL; SL below sweep low, TP at 1:3 RR.",
            height=90,
            key="ai_img_notes",
        )
        if uploaded_img is not None:
            st.image(uploaded_img.getvalue(), caption="Uploaded Reference Chart (Not Historical Data)", width=520)
        if st.button("Analyze Screenshot & Extract Conditions", type="primary", key="ai_img_btn"):
            if uploaded_img is None:
                st.warning("Please upload a chart screenshot first.")
            else:
                try:
                    res = analyze_chart_screenshot(
                        image_bytes=uploaded_img.getvalue(),
                        image_mime=uploaded_img.type or "image/png",
                        user_annotations=annotations,
                        default_symbol=img_sym,
                        provider=prov,
                    )
                    st.session_state["ai_img_result"] = res
                    if res.candidate_spec is not None:
                        from src.strategy.strategy_interpreter import InterpretationDraft

                        st.session_state["ai_draft"] = InterpretationDraft(
                            summary=res.visual_observations,
                            detected_elements={"patterns": res.identified_levels_and_patterns},
                            missing_or_ambiguous=[],
                            clarification_questions=res.clarification_questions,
                            candidate_spec=res.candidate_spec,
                            used_llm=res.used_llm,
                            warnings=res.warnings + [res.disclosure],
                        )
                        st.session_state["ai_approved"] = False
                    else:
                        st.warning(res.visual_observations)
                        for q in res.clarification_questions:
                            st.info(f"Clarification needed: {q}")
                except Exception as exc:
                    st.error(f"Screenshot analysis error: {exc}")

    draft = st.session_state.get("ai_draft")
    if draft is not None:
        st.divider()
        st.subheader("Interpreted Strategy Review & Clarification Gate")
        for w in draft.warnings:
            st.warning(w)
        st.markdown(f"**Interpretation Summary:** {draft.summary}")

        if draft.missing_or_ambiguous:
            st.markdown("**Missing or Ambiguous Rules Identified:**")
            for item in draft.missing_or_ambiguous:
                st.markdown(f"- {item}")

        if draft.clarification_questions:
            st.markdown("**Clarification Questions (answer in Clarifications box & re-interpret if needed):**")
            for q in draft.clarification_questions:
                st.info(q)

        spec = draft.candidate_spec
        st.markdown("**Complete Interpreted Strategy Specification:**")
        st.markdown(explain_strategy_human(spec))
        with st.expander("Raw Structured StrategySpec JSON"):
            st.code(spec.to_json(), language="json")

        approved = st.checkbox(
            "I have reviewed the interpreted rules and approve this strategy for saving & backtesting.",
            key="ai_approve_chk",
        )
        if st.button("Approve & Save Strategy to Library", type="primary", disabled=not approved, key="ai_save_btn"):
            ver = db.save_strategy(spec, notes="Approved in AI Strategy Lab")
            st.success(
                f"Approved and saved `{spec.name}` (ID `{spec.strategy_id}`, v{ver}). "
                "Select it in **Backtesting Workspace** to run on real historical data."
            )
