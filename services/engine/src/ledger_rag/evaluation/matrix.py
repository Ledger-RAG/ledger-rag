"""Multi-LLM benchmark matrix: ``(provider, model, reasoning mode, retrieval profile)`` arms.

Every arm answers the same seeded item sample of one registered dataset split
(normalized ``QAItem``/``CorpusDocument`` records, or raw FinQA) with the same
structured prompt, so arms differ only in what the arm declares. Per arm the report
gives exact and tolerant numeric accuracy, citation grounding, abstention precision
and recall, p50/p95/p99 latency, token usage (prompt, completion, cached prompt),
estimated USD per 1,000 queries and failure/timeout rates, then paired
cluster-bootstrap deltas against a baseline arm and an accuracy/latency/cost Pareto
front.

Rules this module enforces:

- **Held-out splits are sealed.** ``test`` (and FinanceBench's only split,
  ``open_source``) need ``allow_test``; the artifact then carries a loud held-out
  provenance warning. Choose arms, prompts and profiles on ``dev``.
- **Denominators are preserved.** A provider error, timeout or refusal is scored as a
  wrong, ungrounded, non-abstaining answer; no item is ever dropped from a metric.
- **Measured vs fixture.** ``replay-gold`` arms answer with the gold label (an
  offline pipeline check that spends nothing) and are labelled ``fixture``; network
  arms are ``measured``. Costs are *estimates* from prices the arms file supplies.
- **Spend is checkpointed.** Each response is appended to ``responses.jsonl`` keyed
  by ``(dataset_version, item_id, arm_fingerprint)`` and re-used on resume; the
  stored ``messages_sha256`` must match or the run stops. Failed responses are re-used
  too (``retry_failed`` re-attempts them and records the earlier failure).
- **Privacy.** Records keep response tails, ids and digests, never prompts, document
  text or credentials; endpoints and keys come from environment variables named in
  the arms file (``ledgerctl run``) and are never written out.

Retrieval profiles: ``closed-book`` (no context), ``oracle`` (the gold documents),
``oracle+N`` (gold plus N seeded distractor documents, shuffled) and
``retrieved@k`` (the deterministic in-memory BM25 retriever over the dataset corpus
under an explicit tenant/group principal; a lexical baseline, not the production
Qdrant index). Abstention probes pair a question with another company's document;
the correct behaviour there is ``ANSWER: INSUFFICIENT``.
"""

import asyncio
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ledger_rag.core.models import Principal, QueryRequest
from ledger_rag.evaluation import models
from ledger_rag.evaluation.datasets.quality import (
    FINQA_SPLITS,
    finqa_build,
    normalize_text,
    parse_numeric_answer,
)
from ledger_rag.evaluation.datasets.schema import CorpusDocument, QAItem, read_jsonl
from ledger_rag.evaluation.llm import (
    RETRYABLE_STATUS,
    ChatClient,
    Completion,
    GenerationConfig,
    validate_endpoint,
    validate_extra_body,
)
from ledger_rag.evaluation.scoring import StructuredAnswer, parse_structured, score
from ledger_rag.evaluation.uncertainty import latency, paired_cluster_difference, summarize_rows
from ledger_rag.ingestion.chunking import chunk_document
from ledger_rag.retrieval.memory import MemoryRetriever

SCHEMA_VERSION = "1"
PROMPT_VERSION = "matrix-structured-v1"
SYSTEM_PROMPT = """You answer questions about excerpts from company financial reports.
Use only the numbered context (and the earlier conversation, if any). Think briefly, then
end your reply with exactly these three lines:
ANSWER: <final answer>
CONFIDENCE: <integer 0-100, your probability that ANSWER is correct>
CITATIONS: <comma-separated context ids you used, e.g. C1, C3; or NONE>

Rules for the ANSWER line:
- Numbers: one value only, in the units used by the context, without currency symbols,
  thousands separators or scale words, e.g. ANSWER: 9119
- Percentages, percent changes and growth rates: a number with a % sign, e.g. ANSWER: 12.6%
- Other ratios: a plain decimal, e.g. ANSWER: 0.15
- Yes/no questions: ANSWER: yes or ANSWER: no
- Text answers: the exact words from the context; several items separated by " | "
- If the context does not contain what the question needs: ANSWER: INSUFFICIENT"""
USER_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}"
CLOSED_BOOK_CONTEXT = "(no context provided)"

# FinanceBench has no dev split: its only (open-source) split is an evaluation set.
HELD_OUT_SPLITS = frozenset({"test", "open_source"})
HELD_OUT_WARNING = (
    "HELD-OUT SPLIT: results on this split must not be used to choose prompts, arms, "
    "profiles or thresholds. Freeze the configuration on dev first and report this run once."
)
NORMALIZED_DATASETS = ("convfinqa", "tatqa", "financebench", "docfinqa", "sec_filing")
DATASETS = ("finqa", *NORMALIZED_DATASETS)
FINQA_LOADER_VERSION = 1
RESPONSE_TAIL_CHARS = 4000

Provider = Literal["openai", "vllm", "anthropic", "replay-gold"]
METERED_PROVIDERS = frozenset({"openai", "anthropic"})
DEFAULT_ENV: dict[str, tuple[str | None, str | None]] = {
    "openai": ("LEDGER_LLM_BASE_URL", "LEDGER_LLM_API_KEY"),
    "vllm": ("LEDGER_LLM_SERVE_URL", "LEDGER_LLM_SERVE_API_KEY"),
    "anthropic": ("LEDGER_ANTHROPIC_BASE_URL", "LEDGER_ANTHROPIC_API_KEY"),
    "replay-gold": (None, None),
}
ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
INVOCATION_ONLY = frozenset({"allow_test", "retry_failed"})
_LABEL = re.compile(r"[A-Za-z0-9._:@+=-]{1,80}")
_ENV = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_PROFILE = re.compile(r"^(closed-book|oracle|oracle\+(\d{1,2})|retrieved@(\d{1,2}))$")


class HeldOutSplitError(ValueError):
    """A held-out split was requested without an explicit ``allow_test``."""


# --- Configuration -------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalProfile:
    kind: Literal["closed-book", "oracle", "retrieved"]
    n: int = 0  # distractors for ``oracle``, k for ``retrieved``

    @classmethod
    def parse(cls, value: str) -> "RetrievalProfile":
        match = _PROFILE.fullmatch(value)
        if not match:
            raise ValueError(
                f"Unknown retrieval profile {value!r}; use closed-book, oracle, oracle+N "
                "or retrieved@k"
            )
        if match.group(2) is not None:
            distractors = int(match.group(2))
            if not 1 <= distractors <= 20:
                raise ValueError("oracle+N needs 1 <= N <= 20")
            return cls("oracle", distractors)
        if match.group(3) is not None:
            k = int(match.group(3))
            if not 1 <= k <= 10:
                raise ValueError("retrieved@k needs 1 <= k <= 10")
            return cls("retrieved", k)
        return cls("closed-book" if value == "closed-book" else "oracle")


class Pricing(BaseModel):
    """USD per million tokens, copied from the provider's price list (``source``)."""

    model_config = ConfigDict(extra="forbid")

    input_per_mtok: float = Field(ge=0, allow_inf_nan=False)
    output_per_mtok: float = Field(ge=0, allow_inf_nan=False)
    cached_input_per_mtok: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cache_write_per_mtok: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    source: str = Field(min_length=1, max_length=300)

    def cost(self, usage: Mapping[str, int]) -> float:
        prompt = usage.get("prompt_tokens", 0)
        cached = usage.get("cached_prompt_tokens", 0)
        written = usage.get("cache_write_tokens", 0)
        uncached = max(0, prompt - cached - written)
        cached_rate = (
            self.cached_input_per_mtok
            if self.cached_input_per_mtok is not None
            else self.input_per_mtok
        )
        write_rate = (
            self.cache_write_per_mtok
            if self.cache_write_per_mtok is not None
            else self.input_per_mtok
        )
        return (
            uncached * self.input_per_mtok
            + cached * cached_rate
            + written * write_rate
            + usage.get("completion_tokens", 0) * self.output_per_mtok
        ) / 1_000_000


class Arm(BaseModel):
    """One matrix arm. Generation fields left ``None`` use the server default."""

    model_config = ConfigDict(extra="forbid")

    label: str
    provider: Provider
    model: str = Field(min_length=1, max_length=200)
    reasoning_mode: str = Field(default="default", min_length=1, max_length=40)
    reasoning_effort: str | None = Field(default=None, max_length=20)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1, le=131072)
    seed: int | None = None
    top_p: float | None = Field(default=None, gt=0, le=1)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    retrieval_profile: str = "oracle"
    base_url_env: str | None = None
    key_env: str | None = None
    requests_per_minute: float | None = Field(default=None, gt=0)
    concurrency: int = Field(default=4, ge=1, le=256)
    pricing: Pricing | None = None
    baseline: bool = False

    @field_validator("label")
    @classmethod
    def valid_label(cls, value: str) -> str:
        if not _LABEL.fullmatch(value):
            raise ValueError("label must be 1-80 [A-Za-z0-9._:@+=-] characters")
        return value

    @field_validator("retrieval_profile")
    @classmethod
    def valid_profile(cls, value: str) -> str:
        RetrievalProfile.parse(value)
        return value

    @field_validator("base_url_env", "key_env")
    @classmethod
    def valid_env(cls, value: str | None) -> str | None:
        if value is not None and not _ENV.fullmatch(value):
            raise ValueError("Environment variable names must be UPPER_SNAKE_CASE")
        return value

    @model_validator(mode="after")
    def provider_rules(self) -> "Arm":
        validate_extra_body(self.extra_body)
        if self.provider == "anthropic":
            if self.seed is not None:
                raise ValueError("The Anthropic Messages API has no seed parameter")
            reserved = sorted({"system", "output_config", "stop_sequences"} & set(self.extra_body))
            if reserved:
                raise ValueError(f"extra_body may not set {', '.join(reserved)}")
            if self.temperature is not None and self.top_p is not None:
                raise ValueError("Anthropic arms may set temperature or top_p, not both")
        if self.provider == "openai" and self.concurrency > 8:
            raise ValueError("Hosted arms are capped at concurrency 8")
        if self.provider == "vllm" and self.requests_per_minute is not None:
            raise ValueError("Self-hosted arms are not paced; omit requests_per_minute")
        default_url, default_key = DEFAULT_ENV[self.provider]
        if self.base_url_env is None:
            self.base_url_env = default_url
        if self.key_env is None:
            self.key_env = default_key
        return self

    @property
    def profile(self) -> RetrievalProfile:
        return RetrievalProfile.parse(self.retrieval_profile)

    @property
    def evidence(self) -> Literal["measured", "fixture"]:
        return "fixture" if self.provider == "replay-gold" else "measured"

    def generation(self) -> GenerationConfig:
        return GenerationConfig(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            seed=self.seed,
            top_p=self.top_p,
            extra_body=dict(self.extra_body),
            name=self.label,
        )

    def fingerprint(self) -> str:
        """Everything that changes a response; labels, prices and variable names do not.

        The endpoint itself is not part of the fingerprint: each checkpoint record stores
        a digest of the resolved base URL and resume refuses to re-use it elsewhere.
        """
        identity = self.model_dump(
            mode="json",
            exclude={
                "label",
                "pricing",
                "baseline",
                "concurrency",
                "requests_per_minute",
                "key_env",
                "base_url_env",
            },
        )
        identity["prompt_version"] = PROMPT_VERSION
        identity["prompt_sha256"] = prompt_sha256()
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def manifest(self) -> dict[str, Any]:
        return self.model_dump(mode="json") | {
            "fingerprint": self.fingerprint(),
            "evidence": self.evidence,
        }


class MatrixConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arms: list[Arm] = Field(min_length=1)
    seed: int = 13
    limit: int | None = Field(default=None, ge=1)
    abstention_probes: int = Field(default=0, ge=0)
    bootstrap_samples: int = Field(default=2000, ge=100)
    allow_test: bool = False
    retry_failed: bool = False
    # Retrieval principal groups; ``None`` grants every group in the corpus (recorded).
    principal_groups: list[str] | None = None
    rel_tol: float = Field(default=0.01, gt=0, le=0.1)

    @model_validator(mode="after")
    def unique_arms(self) -> "MatrixConfig":
        labels = Counter(arm.label for arm in self.arms)
        duplicates = sorted(label for label, count in labels.items() if count > 1)
        if duplicates:
            raise ValueError(f"Duplicate arm labels: {', '.join(duplicates)}")
        fingerprints = Counter(arm.fingerprint() for arm in self.arms)
        if any(count > 1 for count in fingerprints.values()):
            raise ValueError("Two arms are identical apart from label/pricing")
        if sum(arm.baseline for arm in self.arms) > 1:
            raise ValueError("At most one arm may be the baseline")
        return self

    @property
    def baseline(self) -> Arm:
        return next((arm for arm in self.arms if arm.baseline), self.arms[0])


def prompt_sha256() -> str:
    return hashlib.sha256(f"{SYSTEM_PROMPT}\0{USER_TEMPLATE}".encode()).hexdigest()


def resolve_arm_spec(spec: Mapping[str, Any], models_dir: Path = models.MODELS_DIR) -> Arm:
    """An arm object, optionally expanded from the ``config/models`` registry.

    ``{"label": ..., "registry": "<model id>", "mode": "<mode>"}`` fills the provider,
    served model, generation mode and endpoint variables; explicit fields win.
    """
    data = dict(spec)
    registry = data.pop("registry", None)
    mode_name = data.pop("mode", None)
    if registry is None:
        if mode_name is not None:
            raise ValueError("'mode' applies only to registry arms")
        return Arm.model_validate(data)
    model_spec = models.load(str(registry), models_dir)
    mode_key = str(mode_name or model_spec.default_mode)
    if mode_key not in model_spec.modes:
        raise ValueError(f"{model_spec.id} has no mode {mode_key!r}")
    mode = model_spec.modes[mode_key]
    resolved: dict[str, Any] = {
        "provider": "vllm" if model_spec.kind == "vllm" else "openai",
        "model": model_spec.served_name,
        "reasoning_mode": mode_key,
        "reasoning_effort": mode.reasoning_effort,
        "temperature": mode.temperature,
        "max_tokens": mode.max_tokens,
        "extra_body": dict(mode.extra_body),
    }
    if model_spec.kind == "hosted":
        resolved |= {
            "base_url_env": model_spec.base_url_env,
            "key_env": model_spec.key_env,
            "requests_per_minute": model_spec.requests_per_minute,
        }
    return Arm.model_validate(resolved | data)


def load_config(path: Path, models_dir: Path = models.MODELS_DIR, **overrides: Any) -> MatrixConfig:
    """``{"arms": [...], ...settings}`` or a bare list of arms; CLI overrides win."""
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Arms file is not valid JSON: {exc.msg}") from None
    settings: dict[str, Any] = {"arms": raw} if isinstance(raw, list) else dict(raw)
    # Unsealing a held-out split or re-spending on failures is a per-invocation decision.
    invocation_only = sorted(INVOCATION_ONLY & set(settings))
    if invocation_only:
        raise ValueError(f"Set {', '.join(invocation_only)} on the command line, not in arms files")
    specs = settings.pop("arms", None)
    if not isinstance(specs, list) or not all(isinstance(spec, dict) for spec in specs):
        raise ValueError("Arms must be a JSON list of objects")
    arms = [resolve_arm_spec(spec, models_dir) for spec in specs]
    settings |= {key: value for key, value in overrides.items() if value is not None}
    return MatrixConfig.model_validate(settings | {"arms": arms})


# --- Datasets ------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSplit:
    name: str
    split: str
    version: str
    documents: dict[str, CorpusDocument]
    items: list[QAItem]
    files: dict[str, str]

    @property
    def held_out(self) -> bool:
        return self.split.casefold() in HELD_OUT_SPLITS


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(name: str, split: str, corpus: Mapping[str, str], items: Sequence[QAItem]) -> str:
    """Corpus file digests plus the canonical split items (other splits do not count)."""
    items_digest = hashlib.sha256()
    for item in items:
        items_digest.update(item.model_dump_json().encode() + b"\n")
    identity: dict[str, Any] = {
        "dataset": name,
        "split": split,
        "corpus": dict(sorted(corpus.items())),
        "items_sha256": items_digest.hexdigest(),
    }
    if name == "finqa":
        identity["loader_version"] = FINQA_LOADER_VERSION
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def load_dataset(
    name: str, split: str, *, data_root: Path = Path("data"), dataset_dir: Path | None = None
) -> DatasetSplit:
    """A registered dataset split; the version hashes every input file."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; registered: {', '.join(DATASETS)}")
    if name == "finqa":
        if split not in FINQA_SPLITS:
            raise ValueError(f"FinQA splits are {', '.join(FINQA_SPLITS)}")
        directory = dataset_dir or data_root / "finqa"
        path = directory / f"{split}.json"
        if not path.is_file():
            raise ValueError(f"FinQA split file {path.name} not found; fetch finqa first")
        files = {path.name: file_sha256(path)}
        corpus = dict(files)
        documents, items = finqa_build({split: json.loads(path.read_text(encoding="utf-8"))})
    else:
        directory = dataset_dir or data_root / name / "normalized"
        paths = [directory / "documents.jsonl", directory / "questions.jsonl"]
        if not all(path.is_file() for path in paths):
            raise ValueError(f"{name} is not normalized; run the dataset build command first")
        files = {path.name: file_sha256(path) for path in paths}
        corpus = {paths[0].name: files[paths[0].name]}
        documents = read_jsonl(paths[0], CorpusDocument)
        all_items = read_jsonl(paths[1], QAItem)
        items = [item for item in all_items if item.split == split]
        if not items:
            available = sorted({item.split for item in all_items})
            raise ValueError(f"{name} has no {split!r} items; available: {available}")
    by_id = {document.id: document for document in documents}
    if len(by_id) != len(documents):
        raise ValueError("Document ids must be unique within an evaluation dataset")
    if len({item.id for item in items}) != len(items):
        raise ValueError("Item ids must be unique within a split; run the dataset audit")
    if any(key not in by_id for item in items for key in item.gold_document_ids):
        raise ValueError("Items cite gold documents absent from the corpus; run the audit")
    return DatasetSplit(name, split, _version(name, split, corpus, items), by_id, items, files)


# --- Tasks and contexts --------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    id: str
    item: QAItem
    cluster: str
    should_abstain: bool = False
    # Abstention probes answer from these documents instead of the profile's context.
    context_document_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Block:
    document_id: str
    title: str
    text: str


def cluster_of(item: QAItem) -> str:
    """Resampling unit: explicit cluster (FinQA report), filing, else the first gold page.

    Questions sharing a source succeed or fail together, so the unit is the source:
    FinanceBench's ``doc_name`` filing, ConvFinQA's page (conversations on one page share
    it), TAT-QA's context.
    """
    for key in ("cluster", "doc_name"):
        value = item.metadata.get(key)
        if isinstance(value, str) and value:
            return value
    return item.gold_document_ids[0]


def select_items(items: Sequence[QAItem], limit: int | None, seed: int) -> list[QAItem]:
    """All items, or a seeded uniform sample kept in file order."""
    if limit is None or limit >= len(items):
        return list(items)
    chosen = set(random.Random(seed).sample(range(len(items)), limit))
    return [item for index, item in enumerate(items) if index in chosen]


def _answer_absent(item: QAItem, document: CorpusDocument) -> bool:
    text = normalize_text(document.text)
    needles = {normalize_text(item.answer), *(normalize_text(span) for span in item.answers)}
    return not any(len(needle) >= 2 and needle in text for needle in needles)


def abstention_probes(
    items: Sequence[QAItem], documents: Mapping[str, CorpusDocument], count: int, seed: int
) -> list[Task]:
    """Seeded unanswerable tasks: a question paired with another company's document.

    The swapped document must not be gold for the item, must belong to a different
    company when both are known, and must not contain the normalized gold answer.
    """
    if count < 1 or not items:
        return []
    rng = random.Random(f"probes:{seed}")
    candidates = sorted(documents)
    probes: list[Task] = []
    for item in rng.sample(list(items), min(count, len(items))):
        gold = [documents[key] for key in item.gold_document_ids if key in documents]
        companies = {document.company for document in gold if document.company}
        tenants = {document.tenant_id for document in gold}
        for _ in range(50):
            other = documents[rng.choice(candidates)]
            if (
                other.id not in item.gold_document_ids
                and (not tenants or other.tenant_id in tenants)
                and not (other.company and other.company in companies)
                and _answer_absent(item, other)
            ):
                probes.append(
                    Task(
                        id=f"{item.id}#probe",
                        item=item,
                        cluster=f"probe:{cluster_of(item)}",
                        should_abstain=True,
                        context_document_ids=(other.id,),
                    )
                )
                break
    return sorted(probes, key=lambda task: task.id)


def plan_tasks(dataset: DatasetSplit, config: MatrixConfig) -> list[Task]:
    items = select_items(dataset.items, config.limit, config.seed)
    tasks = [Task(id=item.id, item=item, cluster=cluster_of(item)) for item in items]
    return tasks + abstention_probes(
        items, dataset.documents, config.abstention_probes, config.seed
    )


class ContextBuilder:
    """Deterministic contexts per (profile, task); retrieval results are memoized."""

    def __init__(self, dataset: DatasetSplit, principal_groups: list[str] | None, seed: int):
        self.dataset = dataset
        self.seed = seed
        self.groups = (
            sorted({g for d in dataset.documents.values() for g in d.allowed_groups})
            if principal_groups is None
            else list(principal_groups)
        )
        self._retriever: MemoryRetriever | None = None
        self._cache: dict[tuple[str, str], tuple[list[Block], float]] = {}
        self._lock = asyncio.Lock()

    def _documents(self, identifiers: Sequence[str]) -> list[Block]:
        return [
            Block(key, self.dataset.documents[key].title, self.dataset.documents[key].text)
            for key in identifiers
            if key in self.dataset.documents
        ]

    async def _search(self, task: Task, k: int) -> list[Block]:
        if self._retriever is None:
            self._retriever = MemoryRetriever()
            chunks = [
                chunk
                for document in self.dataset.documents.values()
                for chunk in chunk_document(document.to_document())
            ]
            await self._retriever.upsert(chunks)
        gold = [self.dataset.documents[k] for k in task.item.gold_document_ids]
        tenant = (
            gold[0].tenant_id if gold else next(iter(self.dataset.documents.values())).tenant_id
        )
        principal = Principal(
            subject="matrix-evaluation", tenant_id=tenant, roles=["reader"], groups=self.groups
        )
        hits = await self._retriever.search(
            QueryRequest(question=task.item.question[:4000], top_k=k), principal
        )
        return [Block(hit.chunk.document_id, hit.chunk.title, hit.chunk.text) for hit in hits]

    async def build(self, task: Task, profile: RetrievalProfile) -> tuple[list[Block], float]:
        key = (f"{profile.kind}:{profile.n}", task.id)
        async with self._lock:
            if key in self._cache:
                return self._cache[key]
            started = time.perf_counter()
            if task.context_document_ids is not None:
                blocks = self._documents(task.context_document_ids)
            elif profile.kind == "closed-book":
                blocks = []
            elif profile.kind == "oracle":
                blocks = self._documents(task.item.gold_document_ids)
                if profile.n:
                    rng = random.Random(f"distractors:{self.seed}:{task.id}")
                    pool = sorted(set(self.dataset.documents) - set(task.item.gold_document_ids))
                    blocks += self._documents(rng.sample(pool, min(profile.n, len(pool))))
                    rng.shuffle(blocks)
            else:
                blocks = await self._search(task, profile.n)
            elapsed = (time.perf_counter() - started) * 1000
            self._cache[key] = (blocks, round(elapsed, 3))
            return self._cache[key]


def build_messages(item: QAItem, blocks: Sequence[Block]) -> list[dict[str, str]]:
    context = (
        "\n\n".join(
            f"[C{index}] {block.title}\n{block.text}" for index, block in enumerate(blocks, 1)
        )
        or CLOSED_BOOK_CONTEXT
    )
    history = [{"role": turn.role, "content": turn.content} for turn in item.turns]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=item.question)},
    ]


def messages_sha256(messages: Sequence[Mapping[str, str]]) -> str:
    return hashlib.sha256(json.dumps(list(messages), sort_keys=True).encode()).hexdigest()


# --- Readers -------------------------------------------------------------------------


class Reader(Protocol):
    async def complete(
        self, config: GenerationConfig, messages: list[dict[str, str]]
    ) -> Completion: ...

    async def close(self) -> None: ...


ANTHROPIC_RETRYABLE = RETRYABLE_STATUS | {529}


class AnthropicClient:
    """Bounded Anthropic Messages API client returning the evaluation ``Completion``.

    ``reasoning_effort`` maps to ``output_config.effort``; thinking blocks are never
    scored (their characters are counted). Token usage keeps cache reads and writes
    separately so cost estimates can price them. ``stop_reason: refusal`` is a failure.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        concurrency: int = 4,
        deadline_seconds: float = 300,
        request_timeout: float = 240,
        max_attempts: int = 6,
        requests_per_minute: float | None = None,
        rng: random.Random | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        validate_endpoint(base_url)
        if not 1 <= concurrency <= 8:
            raise ValueError("Hosted concurrency must be between 1 and 8")
        self._url = base_url.rstrip("/") + "/messages"
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout, connect=10),
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            follow_redirects=False,
            transport=transport,
        )
        self._semaphore = asyncio.Semaphore(concurrency)
        self._deadline = deadline_seconds
        self._max_attempts = max_attempts
        self._rng = rng or random.Random(0)
        self._interval = 60 / requests_per_minute if requests_per_minute else 0.0
        self._next = 0.0
        self._pace_lock = asyncio.Lock()

    @staticmethod
    def body(config: GenerationConfig, messages: list[dict[str, str]]) -> dict[str, Any]:
        system = [m["content"] for m in messages if m["role"] == "system"]
        turns: list[dict[str, Any]] = []
        for message in messages:
            if message["role"] == "system":
                continue
            if turns and turns[-1]["role"] == message["role"]:
                turns[-1]["content"] += "\n\n" + message["content"]
            else:
                turns.append({"role": message["role"], "content": message["content"]})
        body: dict[str, Any] = {
            **config.extra_body,
            "model": config.model,
            "max_tokens": config.max_tokens,
            "messages": turns,
        }
        if system:
            body["system"] = "\n\n".join(system)
        if config.temperature is not None:
            body["temperature"] = config.temperature
        if config.top_p is not None:
            body["top_p"] = config.top_p
        if config.reasoning_effort is not None:
            body["output_config"] = {"effort": config.reasoning_effort}
        return body

    @staticmethod
    def parse(payload: Mapping[str, Any]) -> tuple[str, int, str | None, dict[str, int]]:
        texts: list[str] = []
        thinking = 0
        for block in payload.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                texts.append(block["text"])
            elif block.get("type") == "thinking" and isinstance(block.get("thinking"), str):
                thinking += len(block["thinking"])
        raw = payload.get("usage") or {}
        counts = {
            key: raw[key]
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            )
            if isinstance(raw.get(key), int)
        }
        usage: dict[str, int] = {}
        if "input_tokens" in counts:
            usage["prompt_tokens"] = (
                counts["input_tokens"]
                + counts.get("cache_read_input_tokens", 0)
                + counts.get("cache_creation_input_tokens", 0)
            )
            usage["cached_prompt_tokens"] = counts.get("cache_read_input_tokens", 0)
            usage["cache_write_tokens"] = counts.get("cache_creation_input_tokens", 0)
        if "output_tokens" in counts:
            usage["completion_tokens"] = counts["output_tokens"]
        if usage.keys() >= {"prompt_tokens", "completion_tokens"}:
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        stop = payload.get("stop_reason")
        finish = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop"}.get(
            str(stop), str(stop) if stop else None
        )
        return "\n".join(texts), thinking, finish, usage

    async def _pace(self) -> None:
        if not self._interval:
            return
        async with self._pace_lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self._interval
        await asyncio.sleep(slot - now)

    async def complete(
        self, config: GenerationConfig, messages: list[dict[str, str]]
    ) -> Completion:
        body = self.body(config, messages)
        async with self._semaphore:
            start = time.perf_counter()
            deadline = start + self._deadline
            error = "unknown"
            attempt = 0
            while attempt < self._max_attempts:
                attempt += 1
                await self._pace()
                sent = time.perf_counter()
                delay: float | None = None
                try:
                    async with asyncio.timeout(max(1.0, deadline - sent)):
                        response = await self._client.post(self._url, json=body)
                    if response.status_code == 200:
                        text, thinking, finish, usage = self.parse(response.json())
                        now = time.perf_counter()
                        refused = finish == "refusal"
                        return Completion(
                            text="" if refused else text,
                            finish_reason=finish,
                            usage=usage,
                            attempts=attempt,
                            latency_ms=round((now - start) * 1000, 1),
                            error="refusal" if refused else None,
                            service_ms=round((now - sent) * 1000, 1),
                            reasoning_chars=thinking,
                        )
                    error = f"http_{response.status_code}"
                    if response.status_code not in ANTHROPIC_RETRYABLE:
                        break
                    try:
                        delay = float(response.headers.get("retry-after", ""))
                    except ValueError:
                        delay = None
                except TimeoutError:
                    error = "deadline"
                    break
                except (httpx.TransportError, ValueError) as exc:
                    error = type(exc).__name__
                wait = max(delay or 0.0, self._rng.uniform(0, min(30.0, 2.0**attempt)))
                if attempt >= self._max_attempts or time.perf_counter() + wait >= deadline:
                    break
                await asyncio.sleep(wait)
            return Completion(
                text="",
                finish_reason=None,
                usage={},
                attempts=attempt,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=error,
            )

    async def close(self) -> None:
        await self._client.aclose()


def make_reader(arm: Arm, environ: Mapping[str, str]) -> Reader:
    """A network reader for one arm; endpoint and key come from named variables."""
    if arm.provider == "replay-gold":
        raise ValueError("replay-gold arms need no reader")
    base_url = environ.get(arm.base_url_env or "", "")
    if arm.provider == "anthropic" and not base_url:
        base_url = ANTHROPIC_DEFAULT_BASE_URL
    key = environ.get(arm.key_env or "", "")
    if not base_url:
        raise ValueError(f"{arm.label}: set {arm.base_url_env} (ledgerctl run)")
    if arm.provider in METERED_PROVIDERS and not key:
        raise ValueError(f"{arm.label}: set {arm.key_env} (ledgerctl run)")
    if arm.provider == "anthropic":
        return AnthropicClient(
            base_url,
            key,
            concurrency=min(arm.concurrency, 8),
            requests_per_minute=arm.requests_per_minute,
        )
    if arm.provider == "openai":
        return ChatClient(
            base_url,
            key,
            concurrency=min(arm.concurrency, 8),
            endpoint_kind="hosted",
            requests_per_minute=arm.requests_per_minute,
        )
    # Self-hosted batches queue on one server; a slow answer must not become a timeout.
    return ChatClient(
        base_url,
        key or "local-unused",
        concurrency=arm.concurrency,
        endpoint_kind="self-hosted",
        request_timeout=900,
        deadline_seconds=2400,
    )


def endpoint_digest(arm: Arm, environ: Mapping[str, str] | None) -> str | None:
    """SHA-256 of the resolved base URL (never stored in clear); None when unknown."""
    if arm.provider == "replay-gold" or environ is None:
        return None
    base_url = environ.get(arm.base_url_env or "", "")
    if not base_url and arm.provider == "anthropic":
        base_url = ANTHROPIC_DEFAULT_BASE_URL
    return hashlib.sha256(base_url.rstrip("/").encode()).hexdigest() if base_url else None


def replay_gold(task: Task, blocks: Sequence[Block]) -> Completion:
    """Gold answer citing the gold blocks: an offline pipeline check (fixture)."""
    item = task.item
    if task.should_abstain:
        answer = "INSUFFICIENT"
    elif item.answer_type == "percent" and "%" not in item.answer:
        answer = f"{item.answer}%"
    else:
        answer = item.answer
    cited = [f"C{i}" for i, b in enumerate(blocks, 1) if b.document_id in item.gold_document_ids]
    text = f"ANSWER: {answer}\nCONFIDENCE: 100\nCITATIONS: {', '.join(cited) or 'NONE'}"
    return Completion(text=text, finish_reason="stop", usage={}, attempts=0, latency_ms=0.0)


# --- Checkpoint ----------------------------------------------------------------------


def cache_key(dataset_version: str, item_id: str, arm_fingerprint: str) -> str:
    return hashlib.sha256(f"{dataset_version}\0{item_id}\0{arm_fingerprint}".encode()).hexdigest()


class Checkpoint:
    """Append-only JSONL of responses; the last record per key wins on reload."""

    def __init__(self, path: Path, *, repair: bool = True) -> None:
        """``repair=False`` (dry runs, re-scoring) ignores a torn last line without
        touching the file, which a concurrent run may still be writing."""
        self.path = path
        self.records: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        if not path.exists():
            return
        data = path.read_bytes()
        complete = data.rfind(b"\n") + 1
        if complete < len(data) and repair:
            # A write interrupted mid-line: drop the fragment (that call is re-made) so the
            # next append starts on a fresh line instead of corrupting the file.
            with path.open("r+b") as stream:
                stream.truncate(complete)
        for number, line in enumerate(data[:complete].decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"Corrupt checkpoint line {number}") from None
            if not isinstance(record, dict) or not isinstance(record.get("key"), str):
                raise ValueError(f"Corrupt checkpoint line {number}")
            self.records[record["key"]] = record

    async def append(self, record: dict[str, Any]) -> None:
        async with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            await asyncio.to_thread(self._write, line)
            self.records[record["key"]] = record

    def _write(self, line: str) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()


# --- Execution -----------------------------------------------------------------------


@dataclass
class Execution:
    reused: dict[str, int] = field(default_factory=dict)
    new_calls: dict[str, int] = field(default_factory=dict)
    retried_failures: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Prepared:
    blocks: list[Block]
    retrieval_ms: float
    messages_sha256: str


async def plan_run(
    config: MatrixConfig,
    dataset: DatasetSplit,
    tasks: Sequence[Task],
    checkpoint: Checkpoint,
    contexts: ContextBuilder,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, int], dict[tuple[str, str], Prepared]]:
    """Build every context and verify the checkpoint before anything is spent.

    Returns new (uncached) network calls per arm (replay-gold arms make none) and the
    prepared contexts. A cached response whose prompt digest or endpoint differs
    from this run's stops the run here, not after paid calls have started.
    """
    plan: dict[str, int] = {}
    prepared: dict[tuple[str, str], Prepared] = {}
    for arm in config.arms:
        fingerprint = arm.fingerprint()
        endpoint = endpoint_digest(arm, environ)
        count = 0
        for task in tasks:
            blocks, retrieval_ms = await contexts.build(task, arm.profile)
            digest = messages_sha256(build_messages(task.item, blocks))
            prepared[(arm.label, task.id)] = Prepared(blocks, retrieval_ms, digest)
            record = checkpoint.records.get(cache_key(dataset.version, task.id, fingerprint))
            if record is not None:
                if record.get("messages_sha256") != digest:
                    raise ValueError(
                        f"Checkpoint prompt mismatch for {arm.label}/{task.id} (seed, groups "
                        "or corpus changed); use a new run directory"
                    )
                stored = record.get("endpoint_sha256")
                if endpoint is not None and stored is not None and stored != endpoint:
                    raise ValueError(
                        f"Checkpoint endpoint mismatch for {arm.label}; cached responses came "
                        "from another endpoint; use a new run directory"
                    )
            if record is None or (config.retry_failed and record.get("error")):
                count += 1
        plan[arm.label] = 0 if arm.provider == "replay-gold" else count
    return plan, prepared


async def _run_arm(
    arm: Arm,
    reader: Reader | None,
    tasks: Sequence[Task],
    dataset: DatasetSplit,
    prepared: Mapping[tuple[str, str], Prepared],
    checkpoint: Checkpoint,
    config: MatrixConfig,
    execution: Execution,
    endpoint: str | None,
) -> None:
    fingerprint = arm.fingerprint()
    generation = arm.generation()
    semaphore = asyncio.Semaphore(arm.concurrency)

    async def one(task: Task) -> None:
        context = prepared[(arm.label, task.id)]
        blocks, retrieval_ms, digest = (
            context.blocks,
            context.retrieval_ms,
            context.messages_sha256,
        )
        messages = build_messages(task.item, blocks)
        key = cache_key(dataset.version, task.id, fingerprint)
        previous = checkpoint.records.get(key)
        if previous is not None:
            if not (config.retry_failed and previous.get("error")):
                execution.reused[arm.label] = execution.reused.get(arm.label, 0) + 1
                return
            execution.retried_failures[arm.label] = execution.retried_failures.get(arm.label, 0) + 1
        if reader is None and arm.provider != "replay-gold":
            raise RuntimeError(f"{arm.label} has uncached tasks but no reader")
        async with semaphore:
            if reader is None:
                completion = replay_gold(task, blocks)
            else:
                completion = await reader.complete(generation, messages)
        prior = list(previous.get("prior_errors", [])) if previous else []
        if previous and previous.get("error"):
            prior.append(previous["error"])
        await checkpoint.append(
            {
                "key": key,
                "dataset_version": dataset.version,
                "item_id": task.id,
                "arm": arm.label,
                "arm_fingerprint": fingerprint,
                "messages_sha256": digest,
                "endpoint_sha256": endpoint,
                "context_document_ids": [block.document_id for block in blocks],
                "response_tail": completion.text[-RESPONSE_TAIL_CHARS:],
                "finish_reason": completion.finish_reason,
                "error": completion.error,
                "prior_errors": prior,
                "usage": completion.usage,
                "attempts": completion.attempts,
                "generation_ms": completion.latency_ms,
                "retrieval_ms": retrieval_ms,
                "ttft_ms": completion.ttft_ms,
                "reasoning_chars": completion.reasoning_chars,
                "recorded_at": datetime.now(UTC).isoformat(),
            }
        )
        execution.new_calls[arm.label] = execution.new_calls.get(arm.label, 0) + 1

    # A TaskGroup cancels in-flight calls of this arm if one task raises.
    async with asyncio.TaskGroup() as group:
        for task in tasks:
            group.create_task(one(task))


def check_split(dataset: DatasetSplit, allow_test: bool) -> None:
    if dataset.held_out and not allow_test:
        raise HeldOutSplitError(
            f"{dataset.name}/{dataset.split} is a held-out split; tune on dev, then pass "
            "--allow-test once with a frozen configuration"
        )


async def run_matrix(
    config: MatrixConfig,
    dataset: DatasetSplit,
    run_dir: Path,
    *,
    reader_factory: Callable[[Arm], Reader] | None = None,
    environ: Mapping[str, str] | None = None,
    max_new_calls: int | None = None,
    on_plan: Callable[[dict[str, int]], Awaitable[None] | None] | None = None,
) -> dict[str, Any]:
    """Run (or resume) every arm and return the scored artifact; writes nothing else."""
    check_split(dataset, config.allow_test)
    tasks = plan_tasks(dataset, config)
    if not tasks:
        raise ValueError("No tasks to evaluate")
    checkpoint = Checkpoint(run_dir / "responses.jsonl")
    contexts = ContextBuilder(dataset, config.principal_groups, config.seed)
    plan, prepared = await plan_run(config, dataset, tasks, checkpoint, contexts, environ)
    if max_new_calls is not None and sum(plan.values()) > max_new_calls:
        raise ValueError(
            f"Run needs {sum(plan.values())} new calls, above the cap of {max_new_calls}"
        )
    if on_plan is not None:
        pending = on_plan(plan)
        if pending is not None:
            await pending
    factory = reader_factory or (lambda arm: make_reader(arm, environ or {}))
    readers: dict[str, Reader | None] = {}
    execution = Execution()
    try:
        for arm in config.arms:
            needs_reader = arm.provider != "replay-gold" and plan[arm.label] > 0
            readers[arm.label] = factory(arm) if needs_reader else None
        async with asyncio.TaskGroup() as group:
            for arm in config.arms:
                group.create_task(
                    _run_arm(
                        arm,
                        readers[arm.label],
                        tasks,
                        dataset,
                        prepared,
                        checkpoint,
                        config,
                        execution,
                        endpoint_digest(arm, environ),
                    )
                )
    finally:
        for reader in readers.values():
            if reader is not None:
                await reader.close()
    artifact = build_artifact(config, dataset, tasks, checkpoint.records, contexts.groups)
    artifact["execution"] = {
        "reused_responses": execution.reused,
        "new_calls": execution.new_calls,
        "retried_failures": execution.retried_failures,
        "note": "Invocation-specific; excluded from the reproducible sections above.",
    }
    return artifact


# --- Scoring -------------------------------------------------------------------------


def _percent_units(item: QAItem) -> bool:
    return item.answer_type == "percent" and (item.scale == "percent" or "%" in item.answer)


def score_answer(parsed: StructuredAnswer, item: QAItem, rel_tol: float) -> tuple[bool, bool]:
    """(exact, tolerant) against the item's gold answer; see ``scoring`` for the contract.

    Percent answers stated in percent units (TAT-QA ``scale: percent``, FinanceBench
    ``12.5%``) are compared on the ratio scale, so the prediction needs a % sign.
    """
    if parsed.abstained:
        return False, False
    if item.answer_type in {"number", "percent"}:
        gold = parse_numeric_answer(item.answer)
        if gold is None:
            return False, False
        stated = item.metadata.get("answer_text")
        stated_text = stated if isinstance(stated, str) and stated else item.answer
        stated_value = parse_numeric_answer(stated_text) if "%" in stated_text else None
        if stated_value is not None and math.isclose(stated_value, gold, rel_tol=0.01):
            # FinQA sometimes executes percent programs on the percent scale (exe_ans
            # 14.1 for "14.1%"); compare on the ratio scale like every other percent.
            gold /= 100
        elif _percent_units(item):
            gold /= 100
            stated_text = item.answer if "%" in item.answer else f"{item.answer}%"
        result = score(parsed, gold, stated_text, rel_tol=rel_tol)
        return result.exact, result.tolerant
    if item.answer_type == "multi_span":
        gold_spans = item.answers or item.answer.split(" | ")
        predicted = re.split(r"\s*[|;]\s*", parsed.raw or "")
        same = {normalize_text(s) for s in predicted if s.strip()} == {
            normalize_text(s) for s in gold_spans if s.strip()
        }
        return same, same
    result = score(parsed, item.answer, rel_tol=rel_tol)
    return result.exact, result.tolerant


def score_record(task: Task, record: Mapping[str, Any], rel_tol: float) -> dict[str, Any]:
    """One scored row. Failures are wrong, ungrounded and not an abstention."""
    error = record.get("error")
    parsed = parse_structured(record.get("response_tail") or "")
    failed = error is not None
    abstained = parsed.abstained and not failed
    exact = tolerant = False
    grounded = False
    answerable = not task.should_abstain
    context = record.get("context_document_ids") or []
    valid = [n for n in parsed.citations if 1 <= n <= len(context)]
    if answerable and not failed:
        exact, tolerant = score_answer(parsed, task.item, rel_tol)
        cited = {context[n - 1] for n in valid}
        grounded = (
            not abstained
            and bool(cited)
            and len(valid) == len(parsed.citations)
            and cited <= set(task.item.gold_document_ids)
        )
    format_error = None if failed else parsed.format_error
    if format_error == "missing" and record.get("finish_reason") == "length":
        format_error = "truncated"
    usage = record.get("usage") or {}
    return {
        "id": task.id,
        "cluster": task.cluster,
        "answer_type": task.item.answer_type,
        "should_abstain": task.should_abstain,
        "exact": exact,
        "tolerant": tolerant,
        "grounded": grounded,
        "abstained": abstained,
        "failed": failed,
        "timeout": error == "deadline",
        "error": error,
        "format_error": format_error,
        "invalid_citations": len(parsed.citations) - len(valid),
        "total_ms": float(record.get("generation_ms") or 0)
        + float(record.get("retrieval_ms") or 0),
        "generation_ms": float(record.get("generation_ms") or 0),
        "usage": {key: int(value) for key, value in usage.items() if isinstance(value, int)},
        "prior_errors": list(record.get("prior_errors") or []),
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarize_arm(
    arm: Arm, rows: Sequence[Mapping[str, Any]], *, seed: int, samples: int
) -> dict[str, Any]:
    answerable = [row for row in rows if not row["should_abstain"]]
    metric_rows: list[dict[str, float | None]] = []
    for row in rows:
        ans = not row["should_abstain"]
        metric_rows.append(
            {
                "exact": float(row["exact"]) if ans else None,
                "tolerant": float(row["tolerant"]) if ans else None,
                "citation_grounding": float(row["grounded"]) if ans else None,
                "false_abstention_rate": float(row["abstained"]) if ans else None,
                "failure_rate": float(row["failed"]),
                "timeout_rate": float(row["timeout"]),
                "format_failure_rate": float(bool(row["format_error"])),
            }
        )
    metrics = summarize_rows(
        metric_rows, [row["cluster"] for row in rows], seed=seed, samples=samples
    )
    tp = sum(row["should_abstain"] and row["abstained"] for row in rows)
    fp = sum(not row["should_abstain"] and row["abstained"] for row in rows)
    fn = sum(row["should_abstain"] and not row["abstained"] for row in rows)
    answered = [row for row in answerable if not row["abstained"] and not row["failed"]]
    tokens: Counter[str] = Counter()
    for row in rows:
        tokens.update(row["usage"])
    with_usage = [row for row in rows if "completion_tokens" in row["usage"]]
    cost: dict[str, Any] = {"priced": arm.pricing is not None}
    if arm.pricing is not None:
        total = sum(arm.pricing.cost(row["usage"]) for row in rows)
        cost |= {
            "estimated_total_usd": round(total, 6),
            "estimated_usd_per_1k_queries": round(total / len(rows) * 1000, 4) if rows else None,
            "pricing_source": arm.pricing.source,
            "queries_without_usage": len(rows) - len(with_usage),
            "basis": "list prices from the arms file x reported token usage; not an invoice",
        }
    by_type: dict[str, dict[str, Any]] = {}
    for answer_type in sorted({row["answer_type"] for row in answerable}):
        subset = [row for row in answerable if row["answer_type"] == answer_type]
        by_type[answer_type] = {
            "n": len(subset),
            "exact": _rate(sum(row["exact"] for row in subset), len(subset)),
            "tolerant": _rate(sum(row["tolerant"] for row in subset), len(subset)),
        }
    return {
        "evidence": arm.evidence,
        "tasks": len(rows),
        "answerable": len(answerable),
        "abstention_probes": len(rows) - len(answerable),
        "metrics": metrics,
        "citation_grounding_answered": _rate(
            sum(row["grounded"] for row in answered), len(answered)
        ),
        "abstention": {
            "positive_class": "should_abstain (abstention probes)",
            "confusion": {"true_positive": tp, "false_positive": fp, "false_negative": fn},
            "precision": _rate(tp, tp + fp),
            "recall": _rate(tp, tp + fn),
        },
        "failures": {
            "count": sum(row["failed"] for row in rows),
            "timeouts": sum(row["timeout"] for row in rows),
            "by_error": dict(sorted(Counter(str(r["error"]) for r in rows if r["failed"]).items())),
            "first_attempt_failures": sum(
                row["failed"] or bool(row["prior_errors"]) for row in rows
            ),
            "format_errors": dict(
                sorted(Counter(str(r["format_error"]) for r in rows if r["format_error"]).items())
            ),
            "denominator": "every scheduled task; failures count as wrong and ungrounded",
        },
        "latency": {
            "total": latency([row["total_ms"] for row in rows]),
            "generation": latency([row["generation_ms"] for row in rows]),
        },
        "tokens": {
            "total": dict(sorted(tokens.items())),
            "mean_per_query": {
                key: round(value / len(rows), 1) for key, value in sorted(tokens.items())
            }
            if rows
            else {},
            "queries_with_usage": len(with_usage),
        },
        "cost": cost,
        "by_answer_type": by_type,
    }


PAIRED_METRICS = ("exact", "tolerant", "citation_grounding")


def paired_deltas(
    baseline: str,
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    seed: int,
    samples: int,
) -> dict[str, Any]:
    """Arm minus baseline on shared answerable items, with paired cluster-bootstrap CIs."""
    out: dict[str, Any] = {}
    base_rows = [row for row in rows[baseline] if not row["should_abstain"]]
    clusters = {row["id"]: row["cluster"] for row in base_rows}
    for label, arm_rows in rows.items():
        if label == baseline:
            continue
        candidate = [row for row in arm_rows if not row["should_abstain"]]
        deltas: dict[str, Any] = {}
        for metric in PAIRED_METRICS:
            source = "grounded" if metric == "citation_grounding" else metric
            result = paired_cluster_difference(
                {row["id"]: float(row[source]) for row in base_rows},
                {row["id"]: float(row[source]) for row in candidate},
                clusters,
                seed=seed,
                samples=samples,
            )
            low, high = result["ci95"]
            result["significant"] = low is not None and high is not None and (low > 0 or high < 0)
            deltas[metric] = result
        out[label] = deltas
    return out


def pareto_front(summaries: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Arms not dominated on (exact up, p50 latency down, cost per 1k down).

    Cost joins the comparison only when both arms are priced. Fixture (replay-gold)
    arms are excluded whenever a measured arm exists: gold replay would dominate.
    """
    measured = [label for label, s in summaries.items() if s.get("evidence") != "fixture"]
    if measured and len(measured) < len(summaries):
        summaries = {label: summaries[label] for label in measured}

    def point(label: str) -> tuple[float, float, float | None]:
        summary = summaries[label]
        accuracy = summary["metrics"].get("exact", {}).get("mean") or 0.0
        p50 = summary["latency"]["total"].get("p50_ms", math.inf)
        return accuracy, p50, summary["cost"].get("estimated_usd_per_1k_queries")

    front = []
    for label in summaries:
        accuracy, p50, cost = point(label)
        dominated = False
        for other in summaries:
            if other == label:
                continue
            o_accuracy, o_p50, o_cost = point(other)
            cheaper = cheaper_or_equal = True
            if cost is not None and o_cost is not None:
                cheaper, cheaper_or_equal = o_cost < cost, o_cost <= cost
            else:
                cheaper = False
            no_worse = o_accuracy >= accuracy and o_p50 <= p50 and cheaper_or_equal
            better = o_accuracy > accuracy or o_p50 < p50 or cheaper
            if no_worse and better:
                dominated = True
                break
        if not dominated:
            front.append(label)
    return front


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def build_artifact(
    config: MatrixConfig,
    dataset: DatasetSplit,
    tasks: Sequence[Task],
    records: Mapping[str, Mapping[str, Any]],
    principal_groups: Sequence[str],
) -> dict[str, Any]:
    """Deterministic scored artifact from checkpoint records (re-scoring is reproducible)."""
    rows: dict[str, list[dict[str, Any]]] = {}
    for arm in config.arms:
        fingerprint = arm.fingerprint()
        arm_rows = []
        for task in tasks:
            record = records.get(cache_key(dataset.version, task.id, fingerprint))
            if record is None:
                # Never-run tasks (for example an interrupted run) are failures, not gaps.
                record = {"error": "not_run", "response_tail": "", "context_document_ids": []}
            arm_rows.append(score_record(task, record, config.rel_tol))
        rows[arm.label] = arm_rows
    summaries = {
        arm.label: summarize_arm(
            arm, rows[arm.label], seed=config.seed, samples=config.bootstrap_samples
        )
        for arm in config.arms
    }
    evidence = {arm.evidence for arm in config.arms}
    baseline = config.baseline.label
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence": evidence.pop() if len(evidence) == 1 else "mixed",
        "held_out": dataset.held_out,
        "warnings": ([HELD_OUT_WARNING] if dataset.held_out else [])
        + [
            "Costs are estimates from arms-file list prices and reported token usage.",
            "Exact match on free-text answers is a lower bound; no semantic judge is used.",
            "Paired deltas are per-comparison 95% CIs without multiplicity correction.",
            "Latency of re-used responses is the latency recorded when first measured.",
        ],
        "manifest": {
            "created_at": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(),
            "python_version": sys.version.split()[0],
            "dataset": {
                "name": dataset.name,
                "split": dataset.split,
                "version": dataset.version,
                "files_sha256": dataset.files,
                "split_items": len(dataset.items),
            },
            "sample": {
                "seed": config.seed,
                "limit": config.limit,
                "tasks": len(tasks),
                "abstention_probes": sum(task.should_abstain for task in tasks),
                "task_ids_sha256": hashlib.sha256(
                    "\n".join(task.id for task in tasks).encode()
                ).hexdigest(),
            },
            "prompt": {"version": PROMPT_VERSION, "sha256": prompt_sha256()},
            "retrieval_principal": {
                "groups": list(principal_groups),
                "scope": "explicit groups"
                if config.principal_groups is not None
                else ("every group in the corpus (ACL not narrowed)"),
                "backend": "in-memory BM25 (lexical baseline, not the production index)",
            },
            "scoring": {"rel_tol": config.rel_tol, "bootstrap_samples": config.bootstrap_samples},
            "arms": [arm.manifest() for arm in config.arms],
            "baseline": baseline,
            "retry_failed": config.retry_failed,
            "privacy": "Ids, digests and response tails only; no prompts, documents or secrets.",
        },
        "arms": summaries,
        "paired_vs_baseline": paired_deltas(
            baseline, rows, seed=config.seed, samples=config.bootstrap_samples
        ),
        "pareto_front": pareto_front(summaries),
        "rows": rows,
    }


# --- Markdown leaderboard ------------------------------------------------------------


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _metric(summary: Mapping[str, Any], name: str) -> str:
    metric = summary["metrics"].get(name) or {}
    mean, ci = metric.get("mean"), metric.get("ci95") or [None, None]
    if mean is None:
        return "n/a"
    return f"{mean:.3f} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def render_markdown(artifact: Mapping[str, Any]) -> str:
    manifest = artifact["manifest"]
    dataset = manifest["dataset"]
    arms = {arm["label"]: arm for arm in manifest["arms"]}
    lines = [
        f"# Benchmark matrix: {dataset['name']}/{dataset['split']}",
        "",
        f"- Evidence: **{artifact['evidence']}** (fixture arms replay gold labels; "
        "measured arms called real endpoints)",
        f"- Dataset version `{dataset['version'][:16]}`, {manifest['sample']['tasks']} tasks "
        f"({manifest['sample']['abstention_probes']} abstention probes), seed "
        f"{manifest['sample']['seed']}, prompt `{manifest['prompt']['version']}`",
        f"- Baseline: `{manifest['baseline']}`; git `{(manifest['git_commit'] or 'unknown')[:12]}`",
        "",
    ]
    if artifact["held_out"]:
        lines += [f"> **WARNING** {HELD_OUT_WARNING}", ""]
    lines += [
        "| Arm | Evidence | Provider / model | Mode | Retrieval | Exact [95% CI] | Tolerant "
        "| Grounded | Abstain P / R | p50 / p95 / p99 ms | USD / 1k | Fail % | Pareto |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    front = set(artifact["pareto_front"])
    for label, summary in artifact["arms"].items():
        arm = arms[label]
        total = summary["latency"]["total"]
        abstention = summary["abstention"]
        failure = (summary["metrics"].get("failure_rate") or {}).get("mean")
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{label}`",
                    summary["evidence"],
                    f"{arm['provider']} / {arm['model']}",
                    arm["reasoning_mode"],
                    arm["retrieval_profile"],
                    _metric(summary, "exact"),
                    _fmt((summary["metrics"].get("tolerant") or {}).get("mean")),
                    _fmt((summary["metrics"].get("citation_grounding") or {}).get("mean")),
                    f"{_fmt(abstention['precision'], 2)} / {_fmt(abstention['recall'], 2)}",
                    " / ".join(_fmt(total.get(key), 0) for key in ("p50_ms", "p95_ms", "p99_ms")),
                    _fmt(summary["cost"].get("estimated_usd_per_1k_queries"), 2),
                    _fmt(failure * 100 if failure is not None else None, 1),
                    "yes" if label in front else "",
                ]
            )
            + " |"
        )
    if artifact["paired_vs_baseline"]:
        lines += [
            "",
            f"## Paired deltas vs `{manifest['baseline']}` (cluster bootstrap, 95% CI)",
            "",
            "| Arm | Exact | Tolerant | Grounded |",
            "|---|---|---|---|",
        ]
        for label, deltas in artifact["paired_vs_baseline"].items():
            cells = []
            for metric in PAIRED_METRICS:
                result = deltas[metric]
                low, high = result["ci95"]
                mark = " *" if result["significant"] else ""
                cells.append(f"{_fmt(result['delta'])} [{_fmt(low)}, {_fmt(high)}]{mark}")
            lines.append(f"| `{label}` | " + " | ".join(cells) + " |")
        lines += ["", "`*` 95% CI excludes zero (no multiplicity correction)."]
    lines += ["", "## Caveats", "", *(f"- {warning}" for warning in artifact["warnings"]), ""]
    return "\n".join(lines)


def write_outputs(artifact: Mapping[str, Any], run_dir: Path) -> tuple[Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = run_dir / "matrix.json", run_dir / "leaderboard.md"
    json_path.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    markdown_path.write_text(render_markdown(artifact))
    return json_path, markdown_path
