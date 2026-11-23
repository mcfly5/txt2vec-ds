from enum import Enum
from typing import Any, Callable

from pydantic import Field, BaseModel, field_validator
from wunderkafka.time import now
from langchain.docstore.document import Document

ERROR_MESSAGE_LIMIT = 500


class ResponseStatus(str, Enum):
    COMPLETED = 'completed'
    NO_DOCUMENTS = 'no_documents'  # nothing retrieved, LLM not called
    FAILED = 'failed'


class ResponseErrorCode(str, Enum):
    EMBEDDINGS_ERROR = 'EMBEDDINGS_ERROR'
    QDRANT_ERROR = 'QDRANT_ERROR'
    LLM_ERROR = 'LLM_ERROR'
    INTERNAL_ERROR = 'INTERNAL_ERROR'


class RequestOptions(BaseModel):
    """Per-request overrides of the service settings."""
    use_generation: bool = True  # False: skip the LLM, return the documents only
    use_reranker: bool | None = None  # None: use the use_reranker setting
    # Chunks of one source next to each other, in file order; None: use the groupby setting
    groupby: bool | None = None
    # At most this many chunks per source; None: use the max_chunks_from_source setting
    max_chunks_from_source: int | None = Field(default=None, ge=1)


class MessageEvent(BaseModel):
    message: str
    conversation_id: int
    tags: list[str]
    ts: int = 0
    response: str = ''
    doc_array: list[str] = []
    trace_id: str | None = None
    status: ResponseStatus = ResponseStatus.COMPLETED
    error_code: ResponseErrorCode | None = None
    error_message: str | None = None
    options: RequestOptions = Field(default_factory=RequestOptions)

    @field_validator('options', mode='before')
    @classmethod
    def _null_options_to_defaults(cls, value: Any) -> Any:
        # "options": null from the sender means the defaults.
        return {} if value is None else value

    def fail(self, code: ResponseErrorCode, err: Exception | str) -> None:
        self.status = ResponseStatus.FAILED
        self.error_code = code
        self.error_message = str(err)[:ERROR_MESSAGE_LIMIT]

class RetrievedDocument(BaseModel):
    """A document passed to the generator, as returned to the backend."""
    id: str | None = None
    text: str
    source: str | None = None
    headers: list[str] = []  # Header 1..3 that are present, outermost first
    score: float | None = None  # RRF score, rank-based
    rerank_score: float | None = None

    @classmethod
    def from_document(cls, doc: Document) -> 'RetrievedDocument':
        meta = doc.metadata
        point_id = meta.get('id')
        return cls(
            id=str(point_id) if point_id is not None else None,
            text=doc.page_content,
            source=meta.get('source'),
            headers=[meta[k] for k in ('Header 1', 'Header 2', 'Header 3') if meta.get(k)],
            score=meta.get('score'),
            rerank_score=meta.get('rerank_score'),
        )


class ResponseEvent(BaseModel):
    """Payload of the backend callback (POST backend_callback_url)."""
    conversation_id: int
    response: str = ''
    doc_array: list[str] = []
    documents: list[RetrievedDocument] = []
    status: ResponseStatus = ResponseStatus.COMPLETED
    error_code: ResponseErrorCode | None = None
    error_message: str | None = None
    trace_id: str | None = None

class RouteExit(BaseModel):
    client: list[BaseModel] | BaseModel | None = None
    tbq: list[BaseModel] | BaseModel | None = None
    task: Callable[[], Any] | None = None

class Response(BaseModel):
    message: str

class Documents(BaseModel):
    query: str
    documents: list[Document] | None
    event: MessageEvent

class RerankedDocuments(BaseModel):
    query: str
    documents: list[Document] | None
    event: MessageEvent

class FinishEvent(MessageEvent):
    ...

class StartEvent(BaseModel):
    ...

class MetricEvent(BaseModel):
    component: str
    measure: str
    ts: int = Field(default_factory=now)
    value: int = Field(default=0)

class MetricKeyEvent(BaseModel):
    ts: int = Field(default_factory=now)
