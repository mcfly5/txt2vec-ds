import pytest
from langchain_core.documents import Document

from src.events import (
    ERROR_MESSAGE_LIMIT,
    MessageEvent,
    ResponseErrorCode,
    ResponseEvent,
    RequestOptions,
    ResponseStatus,
    RetrievedDocument,
)


def make_event(**kwargs) -> MessageEvent:
    return MessageEvent(message="question", conversation_id=1, tags=[], **kwargs)


def test_message_event_defaults_to_completed():
    event = make_event()
    assert event.status == ResponseStatus.COMPLETED
    assert event.error_code is None
    assert event.error_message is None
    assert event.trace_id is None


def test_fail_sets_status_code_and_message():
    event = make_event()
    event.fail(ResponseErrorCode.QDRANT_ERROR, RuntimeError("connection refused"))
    assert event.status == ResponseStatus.FAILED
    assert event.error_code == ResponseErrorCode.QDRANT_ERROR
    assert event.error_message == "connection refused"


def test_fail_truncates_long_message():
    event = make_event()
    event.fail(ResponseErrorCode.LLM_ERROR, "x" * (ERROR_MESSAGE_LIMIT + 100))
    assert len(event.error_message) == ERROR_MESSAGE_LIMIT


def test_response_event_serializes_enum_values():
    # The backend gets plain strings, not enum names.
    event = ResponseEvent(
        conversation_id=1,
        status=ResponseStatus.FAILED,
        error_code=ResponseErrorCode.EMBEDDINGS_ERROR,
    )
    data = event.model_dump(mode="json")
    assert data["status"] == "failed"
    assert data["error_code"] == "EMBEDDINGS_ERROR"
    assert data["response"] == ""
    assert data["doc_array"] == []
    assert data["documents"] == []


@pytest.mark.parametrize("kwargs", [{}, {"options": None}])
def test_message_event_options_default(kwargs):
    options = make_event(**kwargs).options
    assert options == RequestOptions()
    assert options.use_generation is True
    assert options.use_reranker is None
    assert options.groupby is None
    assert options.max_chunks_from_source is None


def test_message_event_parses_grouping_options():
    event = MessageEvent.model_validate(
        {
            "message": "q",
            "conversation_id": 1,
            "tags": [],
            "options": {"groupby": True, "max_chunks_from_source": 3},
        }
    )
    assert event.options.groupby is True
    assert event.options.max_chunks_from_source == 3


@pytest.mark.parametrize("value", [0, -1])
def test_max_chunks_from_source_must_be_positive(value):
    with pytest.raises(ValueError):
        RequestOptions(max_chunks_from_source=value)


def test_message_event_parses_nested_options():
    event = MessageEvent.model_validate(
        {"message": "q", "conversation_id": 1, "tags": [], "options": {"use_generation": False}}
    )
    assert event.options.use_generation is False
    assert event.options.use_reranker is None


def test_retrieved_document_from_document():
    doc = Document(
        page_content="chunk",
        metadata={
            "source": "a.md",
            "Header 1": "Title",
            "Header 2": "Section",
            "id": 42,
            "score": 0.5,
            "rerank_score": 0.9,
            "tokens": 10,
        },
    )
    assert RetrievedDocument.from_document(doc).model_dump() == {
        "id": "42",
        "text": "chunk",
        "source": "a.md",
        "headers": ["Title", "Section"],
        "score": 0.5,
        "rerank_score": 0.9,
    }


def test_retrieved_document_missing_metadata():
    retrieved = RetrievedDocument.from_document(Document(page_content="chunk", metadata={}))
    assert retrieved.id is None
    assert retrieved.source is None
    assert retrieved.headers == []
    assert retrieved.score is None
    assert retrieved.rerank_score is None
