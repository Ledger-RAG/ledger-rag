"""Declarative corpus specifications (``config/corpora/<id>.toml``).

A spec names one source and fixes everything that defines the resulting index: the
owning tenant, the access policy, chunking, the embedding space and the serving
alias. Every build of a spec lands in a new physical collection
``<alias>__<build_id>``; serving reads the alias, so promotion and rollback are one
atomic alias swap.
"""

import secrets
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ledger_rag.core.config import Quantization
from ledger_rag.ingestion.chunking import ChunkProfile

Classification = Literal["public", "internal", "confidential", "restricted"]
MetadataField = Literal["dataset", "company", "fiscal_year"]
NAME = r"^[a-z][a-z0-9_]{0,47}$"
# 1-256 printable characters, inner spaces allowed (e.g. "company:American Express").
GROUP = r"^[^\s\x00-\x1f](?:[^\x00-\x1f]{0,254}[^\s\x00-\x1f])?$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceSpec(_Strict):
    kind: Literal["dataset", "jsonl", "files"]
    # Dataset registry name (kind = dataset).
    name: str = Field(default="", max_length=64)
    # JSONL of documents (kind = jsonl) or a directory with manifest.jsonl (kind = files),
    # relative to the data root.
    path: str = Field(default="", max_length=512)
    # Parser for kind = files: "auto" picks by file format (native, else Docling).
    parser: Literal["auto", "native", "docling"] = "auto"

    @model_validator(mode="after")
    def complete(self) -> "SourceSpec":
        if self.kind == "dataset" and (not self.name or self.path):
            raise ValueError("A dataset source needs `name` and no `path`")
        if self.kind != "files" and self.parser != "auto":
            raise ValueError("`parser` applies only to a files source")
        if self.kind in {"jsonl", "files"}:
            if not self.path or self.name:
                raise ValueError("A jsonl or files source needs `path` and no `name`")
            if Path(self.path).is_absolute() or ".." in Path(self.path).parts:
                raise ValueError("A source path must be relative to the data root")
        return self


class AccessSpec(_Strict):
    # Groups given to documents that carry none. Empty means tenant-wide visibility.
    default_groups: list[str] = Field(default_factory=list, max_length=100)
    classification: Classification = "internal"

    @field_validator("default_groups")
    @classmethod
    def valid_groups(cls, value: list[str]) -> list[str]:
        import re

        if any(not re.fullmatch(GROUP, group) for group in value):
            raise ValueError("Access groups must be 1-256 printable characters, no edge spaces")
        return value

    @property
    def requires_acl(self) -> bool:
        """Confidential and restricted data may never be visible tenant-wide."""
        return self.classification in {"confidential", "restricted"}


class ProcessingSpec(_Strict):
    chunk_profile: ChunkProfile = "v1"
    # Descriptive fields copied onto documents and chunks (normalized datasets only).
    metadata: list[MetadataField] = Field(default_factory=list)


class EmbeddingSpec(_Strict):
    model: str = Field(pattern=r"^[a-zA-Z0-9._:/-]+$", max_length=180)
    # Immutable Hugging Face commit; a server other than the pinned job may have none.
    revision: str = Field(default="", pattern=r"^([a-f0-9]{40})?$")
    # What serves the model, as declared by the operator (e.g. "vllm-0.9", "ollama").
    # Empty means the TEI float16 job, which needs a pinned Hugging Face revision.
    runtime: str = Field(default="", max_length=32, pattern=r"^[a-zA-Z0-9._+-]*$")
    dimensions: int = Field(ge=32, le=8192)
    quantization: Quantization = "none"

    @model_validator(mode="after")
    def identified(self) -> "EmbeddingSpec":
        if not self.runtime and (not self.revision or self.model.count("/") != 1):
            raise ValueError(
                "An embedding needs either a Hugging Face `model` (org/name) with its "
                "`revision`, or the `runtime` that serves it"
            )
        return self

    @property
    def space_id(self) -> str:
        """Without a runtime, the identity the TEI ingestion job records."""
        runtime = self.runtime or "tei-1.8-float16"
        pin = f"@{self.revision}" if self.revision else ""
        return f"{runtime}:{self.model}{pin}"


class IndexSpec(_Strict):
    alias: str = Field(pattern=NAME)
    keep_builds: int = Field(default=2, ge=1, le=10)


class GateSpec(_Strict):
    """Retrieval-quality gate that must pass before the serving alias moves."""

    # Golden cases (JSON, see ``corpus.promotion.GoldenSet``), relative to the data root.
    golden: str = Field(min_length=1, max_length=512)
    k: int = Field(default=5, ge=1, le=10)
    min_ndcg: float = Field(default=0.0, ge=0, le=1)
    min_mrr: float = Field(default=0.0, ge=0, le=1)
    min_recall: float = Field(default=0.0, ge=0, le=1)
    # Largest allowed absolute drop of any metric against the serving build.
    max_regression: float = Field(default=0.02, ge=0, le=1)

    @field_validator("golden")
    @classmethod
    def relative(cls, value: str) -> str:
        if Path(value).is_absolute() or ".." in Path(value).parts:
            raise ValueError("The golden set path must be relative to the data root")
        return value


class CorpusSpec(_Strict):
    id: str = Field(pattern=NAME)
    description: str = Field(min_length=1, max_length=300)
    tenant: str = Field(min_length=1, max_length=200)
    source: SourceSpec
    access: AccessSpec = AccessSpec()
    processing: ProcessingSpec = ProcessingSpec()
    embedding: EmbeddingSpec
    index: IndexSpec
    gate: GateSpec | None = None

    def build_collection(self, build_id: str) -> str:
        return f"{self.index.alias}__{build_id}"


def new_build_id(now: datetime | None = None) -> str:
    """Sortable, collision-resistant build identifier, e.g. ``20261109t120501_a1b2c3``."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dt%H%M%S")
    return f"{stamp}_{secrets.token_hex(3)}"


def load_spec(path: Path) -> CorpusSpec:
    with path.open("rb") as stream:
        spec = CorpusSpec.model_validate(tomllib.load(stream))
    if spec.id != path.stem:
        raise ValueError(f"Corpus id {spec.id!r} must match its file name {path.name!r}")
    return spec


def spec_path(name_or_path: str, root: Path) -> Path:
    """Resolve ``finqa`` to ``<root>/config/corpora/finqa.toml``; accept explicit paths."""
    candidate = Path(name_or_path)
    if candidate.suffix == ".toml":
        return candidate
    return root / "config" / "corpora" / f"{name_or_path}.toml"
