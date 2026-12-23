from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from docuquery import pipeline
from tests.conftest import FakeEmbedder, FakeLLM

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REPLY = "Radon is a gas [epa-radon-guide.pdf, p.2]."


def start(monkeypatch: pytest.MonkeyPatch, llm: FakeLLM | None) -> AppTest:
    st.cache_resource.clear()
    models = pipeline.Models(FakeEmbedder(), None, llm)
    monkeypatch.setattr(pipeline, "load_models", lambda _: models)
    return AppTest.from_file(APP, default_timeout=30).run()


def click(app: AppTest, label: str) -> AppTest:
    return next(button for button in app.button if button.label == label).click().run()


def test_starts_empty_with_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    app = start(monkeypatch, None)

    assert not app.exception
    assert app.title[0].value == "DocuQuery"
    assert "sample documents" in app.info[0].value
    assert app.chat_input[0].disabled


def test_samples_question_history_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    app = click(start(monkeypatch, FakeLLM(REPLY)), "Use sample documents")
    app.chat_input[0].set_value("What is radon gas?").run()
    app.chat_input[0].set_value("And again?").run()

    assert not app.exception
    assert len(app.chat_message) == 4
    assert len(app.expander) == 2
    # Streamlit prints the value of bare expressions, which once put help pages in the history.
    assert not app.get("doc_string")
    assert not any("None" in markdown.value for markdown in app.markdown)
    assert app.expander[0].label == "Sources"
    assert any("Gemini (fake-llm)" in caption.value for caption in app.caption)

    assert len(click(app, "Clear chat").chat_message) == 0


def test_fallback_is_labelled(monkeypatch: pytest.MonkeyPatch) -> None:
    app = click(start(monkeypatch, None), "Use sample documents")
    app.chat_input[0].set_value("What is radon gas?").run()

    assert any("Extractive fallback" in caption.value for caption in app.caption)
    assert "No API key" in app.info[0].value


def test_removing_samples_empties_the_index(monkeypatch: pytest.MonkeyPatch) -> None:
    app = click(start(monkeypatch, None), "Use sample documents")
    assert not app.chat_input[0].disabled
    assert click(app, "Remove sample documents").chat_input[0].disabled


def test_unreadable_document_is_reported_in_the_sidebar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "broken.pdf").write_bytes(b"junk")
    monkeypatch.setenv("SAMPLE_DIR", str(tmp_path))
    app = click(start(monkeypatch, None), "Use sample documents")

    assert "could not be read" in app.sidebar.error[0].value
    assert app.chat_input[0].disabled


def test_interrupted_question_is_answered_on_the_next_run(monkeypatch: pytest.MonkeyPatch) -> None:
    app = click(start(monkeypatch, FakeLLM(REPLY)), "Use sample documents")
    app.session_state["messages"] = ["What is radon gas?"]
    app.run()

    assert len(app.chat_message) == 2
    assert len(app.run().chat_message) == 2


def test_unexpected_error_is_shown_once_and_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(ZeroDivisionError())
    app = click(start(monkeypatch, llm), "Use sample documents")
    app.chat_input[0].set_value("What is radon gas?").run()
    assert "Something went wrong" in app.error[0].value

    llm.prompt = ""
    app.run()
    assert llm.prompt == ""
    assert not app.exception


def test_key_added_while_running_is_picked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    app = start(monkeypatch, None)
    assert not any("Google Gemini" in caption.value for caption in app.caption)

    with_key = pipeline.Models(FakeEmbedder(), None, FakeLLM(REPLY))
    monkeypatch.setattr(pipeline, "load_models", lambda _: with_key)
    monkeypatch.setenv("GEMINI_API_KEY", "added-later")
    app = click(app.run(), "Use sample documents")
    app.chat_input[0].set_value("What is radon gas?").run()

    assert any("Gemini (fake-llm)" in caption.value for caption in app.caption)
