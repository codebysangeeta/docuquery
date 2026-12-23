"""Streamlit interface and entry point for Hugging Face Spaces."""

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from docuquery import pipeline
from docuquery.citations import Citation
from docuquery.config import Settings
from docuquery.ingest import IngestError
from docuquery.pipeline import Answer, AnswerMode, QuestionError

logger = logging.getLogger(__name__)

SAMPLE_DIR = Path(os.getenv("SAMPLE_DIR", Path(__file__).parent / "sample_docs"))
CHUNK_SIZES = [300, 600, 900, 1200]


@dataclass(frozen=True, slots=True)
class Choices:
    """What the visitor picked in the sidebar, and where to show document errors."""

    documents: dict[str, bytes]
    chunk_size: int
    top_k: int
    rerank: bool
    error_area: DeltaGenerator


@dataclass(frozen=True, slots=True)
class Failure:
    """A question that could not be answered, kept in the history in place of an answer."""

    message: str


def load_settings() -> Settings:
    """Read the settings afresh, so a key added while the app is running is picked up."""
    try:
        # Streamlit copies top-level secrets into environment variables, which Settings reads.
        st.secrets.load_if_toml_exists()
    except Exception as error:  # do not log the message, which could quote the key
        logger.warning("The Streamlit secrets could not be read: %s", type(error).__name__)
    return Settings()


@st.cache_resource(show_spinner=False, max_entries=1)
def shared_models(api_key: str) -> pipeline.Models:
    """Load the models once and share them between all visitors, until the API key changes."""
    if not api_key:
        logger.warning("GEMINI_API_KEY is not set. Names in the secrets: %s", secret_names())
    return pipeline.load_models(load_settings())


def secret_names() -> list[str]:
    """Names, never values, of the top-level secrets, to help find a misnamed key."""
    try:
        return sorted(st.secrets)
    except Exception:  # there is no secrets file, or it is not valid TOML
        return []


def current_models(settings: Settings) -> pipeline.Models:
    """Return the shared models for the current API key."""
    key = settings.gemini_api_key
    return shared_models(key.get_secret_value().strip() if key else "")


def init_state() -> None:
    """Give each visitor their own documents and chat."""
    defaults = {"messages": [], "use_samples": False, "indexed": {}, "errors": {}}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def sidebar(settings: Settings, uses_gemini: bool) -> Choices:
    """Draw the sidebar and return what the visitor chose."""
    with st.sidebar:
        st.header("Documents")
        uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
        error_area = st.container()
        action = "Remove" if st.session_state.use_samples else "Use"
        if st.button(f"{action} sample documents", use_container_width=True):
            st.session_state.use_samples = not st.session_state.use_samples
            st.rerun()

        st.header("Settings")
        top_k = st.slider("Passages per answer (top-k)", 1, 20, settings.top_k)
        rerank = st.toggle(
            "Re-rank results",
            settings.use_reranker,
            help="Reads each candidate passage more closely. Slower, but can find better matches.",
        )
        sizes = sorted({*CHUNK_SIZES, settings.chunk_size})
        chunk_size = st.select_slider(
            "Chunk size (characters)",
            sizes,
            settings.chunk_size,
            help="Changing this processes your documents again.",
        )
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
        if uses_gemini:
            st.caption(
                "Questions and matching passages are sent to Google Gemini. "
                "Please don't upload confidential files."
            )

    documents: dict[str, bytes] = {}
    if st.session_state.use_samples:
        documents |= {path.name: path.read_bytes() for path in sorted(SAMPLE_DIR.glob("*.pdf"))}
    documents |= {upload.name: upload.getvalue() for upload in uploads or []}
    return Choices(documents, chunk_size, top_k, rerank, error_area)


def sync_index(
    settings: Settings, models: pipeline.Models, documents: dict[str, bytes], chunk_size: int
) -> pipeline.DocuQuery:
    """Bring this visitor's index in line with the chosen documents, doing only new work."""
    state = st.session_state
    wanted = {name: hashlib.sha256(data).hexdigest() for name, data in documents.items()}
    removed = state.indexed.keys() - wanted.keys()
    outdated = state.get("models") is not models or state.chunk_size != chunk_size
    if outdated or removed:
        state.app = pipeline.create_pipeline(settings, models)
        state.models, state.chunk_size, state.indexed, state.errors = models, chunk_size, {}, {}

    for name, digest in wanted.items():
        if state.indexed.get(name) == digest:
            continue
        state.errors.pop(name, None)
        with st.spinner(f"Processing {name}…"):
            try:
                state.app.add_document(documents[name], name, chunk_size)
            except IngestError as error:
                state.errors[name] = str(error)
        state.indexed[name] = digest  # failed files too, so they are not retried on every click
    return state.app


def show_answer(answer: Answer) -> None:
    """Draw an answer with its notices, how it was made, and its sources."""
    st.markdown(answer.text.replace("$", "\\$"))  # Streamlit reads $...$ as a formula
    for notice in answer.notices:
        st.info(notice)
    mode = f"Gemini ({answer.model})" if answer.mode is AnswerMode.LLM else "Extractive fallback"
    st.caption(f"{mode} · {answer.timings.total:.1f} s")

    with st.expander("Sources" if answer.found else "Passages searched"):
        for item in answer.retrieved:
            chunk = item.chunk
            cited = Citation(chunk.source, chunk.page) in answer.citations
            suffix = " · cited" if cited and answer.mode is AnswerMode.LLM else ""
            st.markdown(f"**{chunk.source}, page {chunk.page}**{suffix}")
            st.text(chunk.text)


def show_message(message: str | Answer | Failure) -> None:
    """Draw one entry of the chat history. Plain strings are the visitor's questions."""
    with st.chat_message("user" if isinstance(message, str) else "assistant"):
        if isinstance(message, Answer):
            show_answer(message)
        elif isinstance(message, Failure):
            st.error(message.message)
        else:
            st.markdown(message)


def answer(app: pipeline.DocuQuery, question: str, choices: Choices) -> Answer | Failure:
    """Ask the pipeline, turning any error into a message for the visitor."""
    try:
        return app.ask(question, top_k=choices.top_k, rerank=choices.rerank)
    except QuestionError as error:
        return Failure(str(error))
    except Exception:
        logger.exception("Could not answer a question")
        return Failure("Something went wrong while answering. Please try again.")


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="DocuQuery", page_icon=":material/description:")
    init_state()
    st.title("DocuQuery")
    st.write("Ask questions about your PDFs and get answers with page citations.")

    settings = load_settings()
    models = current_models(settings)
    choices = sidebar(settings, models.llm is not None)
    app = sync_index(settings, models, choices.documents, choices.chunk_size)
    for error in st.session_state.errors.values():
        choices.error_area.error(error)
    if app.index.sources:
        st.caption("Ready: " + ", ".join(app.index.sources))
    else:
        st.info("Upload a PDF or choose the sample documents in the sidebar to begin.")

    messages = st.session_state.messages
    question = st.chat_input("Ask a question", disabled=not app.index.sources)
    if question:
        messages.append(question)
    for message in messages:
        show_message(message)

    # Any click makes Streamlit restart this script, even while an answer is on its way. Checking
    # the history, not the input box, means an interrupted question is picked up again.
    if messages and isinstance(messages[-1], str):
        with st.spinner("Searching your documents…"):
            reply = answer(app, messages[-1], choices)
        messages.append(reply)
        show_message(reply)


main()
