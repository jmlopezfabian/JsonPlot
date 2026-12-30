"""JsonPlot in the browser.

    streamlit run demo/app.py

A contract (JSON) plus a table draws a chart. Without an API key the prepared
contracts and the editor work; with one, a model writes the contract.
"""

from __future__ import annotations

import hashlib
import re

import streamlit as st

import demo_core as core

REPO = "https://github.com/jmlopezfabian/JsonPlot"

st.set_page_config(page_title="JsonPlot demo", page_icon=":bar_chart:", layout="wide")


def plain(text: object) -> str:
    """Text from a file or a model, shown as written rather than as Markdown."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$:])", r"\\\1", str(text))


def show_errors(errors: list[dict]) -> None:
    for error in errors:
        lines = [f"**{plain(error.get('code'))}** at {plain(error.get('path'))}",
                 plain(error.get("message"))]
        if error.get("hint"):
            lines.append(f"*Hint:* {plain(error['hint'])}")
        if error.get("did_you_mean"):
            suggested = error["did_you_mean"]
            if isinstance(suggested, list):
                suggested = ", ".join(map(str, suggested))
            lines.append(f"*Did you mean:* {plain(suggested)}")
        st.error("  \n".join(lines))


def put(contract: str, source: str) -> None:
    """Place a contract in the editor. `source` says who wrote it."""
    st.session_state.contract = contract
    st.session_state.source = source
    st.session_state.rounds = []


def pick_example() -> None:
    chosen = st.session_state.example
    if chosen is None:
        return
    example = st.session_state.examples[chosen]
    put(core.pretty(example.contract), "prepared")
    st.session_state.fix = core.pretty(example.fixed) if example.fixed else None


def unpick() -> None:
    st.session_state.example = None


def apply_fix() -> None:
    put(st.session_state.fix, "correction")
    st.session_state.fix = None


def edited() -> None:
    st.session_state.source = "edited"
    st.session_state.rounds = []
    st.session_state.fix = None


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Data")
    origin = st.radio("Data", ["Sample sales", "Upload a CSV"], label_visibility="collapsed")
    upload = None
    if origin == "Upload a CSV":
        upload = st.file_uploader(
            "CSV file", type=["csv", "tsv", "txt"], max_upload_size=2,
            help=f"Up to 2 MB, {core.MAX_ROWS:,} rows and {core.MAX_COLUMNS} columns. "
                 "Kept in memory for your session only.")

    st.header("Model (optional)")
    kind = st.radio("Provider", [core.ANTHROPIC, core.GEMINI, "OpenAI-compatible"])
    if kind == core.ANTHROPIC:
        provider = core.ANTHROPIC
        default_model, placeholder = core.ANTHROPIC_MODEL, ""
    elif kind == core.GEMINI:
        provider = core.GEMINI
        default_model, placeholder = core.GEMINI_MODEL, ""
        st.caption("Google has a free tier: get a key in "
                   "[AI Studio](https://aistudio.google.com/apikey). It uses free-tier "
                   "content to improve its products, so do not use it with private data.")
    else:
        provider = st.selectbox("Endpoint", [p for p in core.COMPATIBLE if p != core.GEMINI])
        default_model, placeholder = "", "a model ID from this provider"
    # one box per provider, so a key is never sent to a different company
    key = st.text_input("API key", type="password", key=f"key_{provider}",
                        autocomplete="off").strip()
    model = st.text_input("Model", default_model, key=f"model_{provider}",
                          placeholder=placeholder).strip()
    st.caption(
        "Your key stays in this session's memory: it is not logged, cached or written "
        f"to disk by this app. When you ask a question, **{provider}** receives your "
        "question, the column names and types, row and distinct counts, the minimum and "
        "maximum of number and date columns, and up to 3 example values from each text "
        "column. If a contract has to be repaired, the error messages go too, and they "
        "can quote names or values. The other rows are not sent.")

# ---------------------------------------------------------------- data

st.title("JsonPlot")
st.markdown(
    "A language model writes a **JSON contract**, the library validates it and draws the "
    "chart from your table. No generated code is ever executed.  \n"
    f"[Source on GitHub]({REPO}) · `pip install jsonplot`")

df, data_id = core.sample(), "sample"
if origin == "Upload a CSV":
    if upload is None:
        st.info("Choose a CSV in the sidebar. The sample data is shown until you do.")
    else:
        raw = upload.getvalue()
        try:
            df = core.read_csv(raw)
            data_id = hashlib.sha256(raw).hexdigest()
        except core.BadUpload as problem:
            st.warning(f"{problem} The sample data is shown instead.")

if st.session_state.get("data_id") != data_id:
    examples = core.SAMPLE_EXAMPLES if data_id == "sample" else core.starters(df)
    st.session_state.data_id = data_id
    st.session_state.examples = {e.question: e for e in examples}
    st.session_state.example = examples[0].question if examples else None
    st.session_state.fix = None
    put(core.pretty(examples[0].contract) if examples else "{}", "prepared")

with st.expander(f"The data: {len(df):,} rows, {len(df.columns)} columns"):
    st.dataframe(df.head(100), hide_index=True)

# ---------------------------------------------------------------- questions

st.pills("Prepared examples (written by hand, not by a model)",
         list(st.session_state.examples), key="example", on_change=pick_example)

dark = st.context.theme.type == "dark"

with st.form("ask", border=False):
    question = st.text_input("Or ask your own question", max_chars=core.MAX_QUESTION,
                             placeholder="Average price per region, highest first")
    asked = st.form_submit_button("Ask the model", type="primary",
                                  on_click=unpick if key and model else None)

if asked:
    if not key:
        st.info("Add an API key in the sidebar to ask a model. The prepared examples and "
                "the contract editor work without one.")
    elif not model:
        st.info("Write a model ID in the sidebar.")
    elif not question.strip():
        st.info("Write a question first.")
    else:
        try:
            with st.spinner("Asking the model…"):
                answer = core.ask(provider, key, model, question.strip(), df, dark)
        except core.ModelFailed as problem:
            st.error(str(problem))
        else:
            put(answer.contract, f"model:{model}")
            st.session_state.rounds = answer.rounds
            st.session_state.fix = None

# ---------------------------------------------------------------- contract and chart

left, right = st.columns([2, 3], gap="large")

with left:
    st.subheader("Contract")
    source = st.session_state.source
    if source == "prepared":
        st.badge("Prepared by hand, not model output", color="gray")
    elif source == "correction":
        st.badge("Prepared correction, not model output", color="gray")
    elif source == "edited":
        st.badge("Edited by you", color="blue")
    else:
        st.badge(f"Written by {plain(source.removeprefix('model:'))}", color="green")
    st.text_area("Contract", key="contract", height=300, on_change=edited,
                 max_chars=core.MAX_CONTRACT, label_visibility="collapsed")
    st.caption("Edit it, then press Ctrl+Enter (⌘+Enter) or click outside to redraw. "
               "`output` settings are ignored in this demo.")

drawing = core.draw(st.session_state.contract, df, dark)

with right:
    st.subheader("Chart")
    if drawing.png:
        st.image(drawing.png, width="stretch")
    elif drawing.failure:
        st.error(drawing.failure)
    else:
        st.markdown("The contract did not validate, so nothing was drawn. These are the "
                    "errors a model receives to repair it:")
        show_errors(drawing.errors)
        if st.session_state.fix:
            st.markdown("**Corrected version** (prepared):")
            st.code(st.session_state.fix, language="json")
            st.button("Use the corrected contract", on_click=apply_fix)
    for number, errors in enumerate(st.session_state.rounds, 1):
        with st.expander(f"Attempt {number} failed validation"):
            show_errors(errors)

with st.expander("What a model is told about this data"):
    st.caption("The system prompt sent with a question, generated by `jp.contract(df)`.")
    st.code(core.system_prompt(df), language="markdown", height=300)

st.divider()
st.code("pip install jsonplot", language="bash")
st.markdown(f"[JsonPlot on GitHub]({REPO}) · [on PyPI](https://pypi.org/project/jsonplot/)")
