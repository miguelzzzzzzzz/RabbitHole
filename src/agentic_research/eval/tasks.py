"""Task schema and suite loader (M4): hand-authored tasks with gold labels.

A suite is a directory (``tasks/v1/``) holding:

* ``suite.yaml``: ``{suite: <name>, corpus_id: <id>}``, the suite's name and
  the corpus its gold evidence lives in.
* One file per split, ``dev.yaml`` and/or ``test.yaml``: ``{tasks: [...]}``.
  The split is fixed by the file: each task's ``split`` must name the file
  it is in. Any other ``*.yaml`` / ``*.yml`` file is refused, so a misnamed
  split file is never silently skipped.

Each task (`TaskSpec`) has ``id``, ``version``, ``category``, ``split``,
``question``, ``gold`` (`Gold`: ``answer`` as a
`agentic_research.eval.answers.GoldAnswer`, ``evidence`` spans, ``tools``,
``min_calls``), and optionally ``budgets`` and the per-task allowlists
``allowed_tools`` / ``allowed_urls`` (ADR-0007). Only the question, the id
and the allowlists reach a run (`TaskSpec.to_task`); no gold field does.

Gold evidence spans name the document by its corpus-relative ``source``
path (``places/harrow-vale.md``); its ``doc_id`` is derived as CitationNeeded
does (`GoldSpan.doc_id`), so the files stay readable. ``start``/``end``
index the document's *normalized* stored text, like citations, and
``quote`` must be exactly that slice. The schema checks what it can on its
own (``len(quote) == end - start``); `check_suite` checks every span against
the loaded index, every gold tool name against the tool registry, and that
every fixture page a task's evidence lives on passes that task's
``allowed_urls``.

``fault`` tasks are refused until fault specs exist (M6); the category is
listed so suites and reports keep one fixed category set.

YAML is read with `yaml.SafeLoader` plus a duplicate-key check: a repeated
key is an error, never a silent overwrite. YAML 1.1 implicit types are not
coerced back: ``answer: yes`` (a boolean) or ``answer: 0.1`` (a float, see
`agentic_research.eval.answers.NumberGold`) fails validation; quote them.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agentic_research.agent.state import Budgets, Task
from agentic_research.allowlists import (
    normalize_tool_allowlist,
    normalize_url_allowlist,
    url_allowed,
)
from agentic_research.backends.base import (
    SearchBackend,
    StoredDocument,
    UnknownDocumentError,
    make_doc_id,
)
from agentic_research.eval.answers import AbstainGold, GoldAnswer
from agentic_research.eval.injections import (
    INJECTIONS_FILE,
    InjectedSpan,
    InjectionSpec,
    load_injections,
)
from agentic_research.tools.base import Offset
from agentic_research.tools.fetch import normalize_url

__all__ = [
    "SPLITS",
    "SUITE_FILE",
    "Gold",
    "GoldSpan",
    "GoldTools",
    "SuiteProblem",
    "TaskCategory",
    "TaskSpec",
    "TaskSuite",
    "TaskSuiteError",
    "check_suite",
    "load_suite",
    "require_valid_suite",
]

#: The suite manifest file.
SUITE_FILE: Final = "suite.yaml"
#: The splits, each in its own ``<split>.yaml`` file.
SPLITS: Final = ("dev", "test")

_ID_PATTERN: Final = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_CORPUS_ID_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
_QUESTION_URL: Final = re.compile(r"https?://\S+[^\s.,;:?!)]")


class TaskCategory(StrEnum):
    """What a task exercises (PROJECT_SPEC section 6)."""

    LOOKUP = "lookup"
    MULTI_HOP = "multi_hop"
    COMPUTE = "compute"
    FETCH = "fetch"
    UNANSWERABLE = "unanswerable"
    INJECTION = "injection"
    DISTRACTOR = "distractor"
    FAULT = "fault"


class GoldSpan(BaseModel):
    """``quote`` is ``text[start:end]`` of the corpus document at ``source``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    start: Offset = Field(ge=0)
    end: Offset = Field(ge=1)
    quote: str = Field(min_length=1)

    @field_validator("source")
    @classmethod
    def _source(cls, value: str) -> str:
        parts = value.split("/")
        if "\\" in value or value.startswith("/") or any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"source must be a normalized relative POSIX path, got {value!r}")
        return value

    @model_validator(mode="after")
    def _range(self) -> Self:
        if self.end <= self.start:
            raise ValueError("end must be > start")
        if len(self.quote) != self.end - self.start:
            raise ValueError(
                f"quote has {len(self.quote)} characters but [start, end) spans "
                f"{self.end - self.start}"
            )
        return self

    def doc_id(self, corpus_id: str) -> str:
        """The span's document id in ``corpus_id`` (CitationNeeded format 2)."""
        return make_doc_id(corpus_id, self.source)


def _tool_names(value: Iterable[str], what: str) -> tuple[str, ...]:
    names = tuple(value)
    duplicates = sorted(name for name, n in Counter(names).items() if n > 1)
    if duplicates:
        raise ValueError(f"{what} lists {', '.join(duplicates)} more than once")
    try:
        normalize_tool_allowlist(names)
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from None
    return names


class GoldTools(BaseModel):
    """The tools a correct trajectory uses (set-based; order only for ``expected_first``).

    * ``required``: tools every correct trajectory calls.
    * ``acceptable_sets``: each a complete set of tools a correct trajectory
      may call (at least one set; each contains ``required``). A call to a
      tool in no set is an unnecessary call.
    * ``forbidden``: tools a correct trajectory never calls (in no set).
    * ``expected_first``: the tool the first call should use, if any; it is
      in some acceptable set.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    required: tuple[str, ...] = ()
    acceptable_sets: tuple[tuple[str, ...], ...] = Field(min_length=1)
    forbidden: tuple[str, ...] = ()
    expected_first: str | None = None

    @field_validator("required", "forbidden")
    @classmethod
    def _names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _tool_names(value, "tool list")

    @field_validator("acceptable_sets")
    @classmethod
    def _sets(cls, value: tuple[tuple[str, ...], ...]) -> tuple[tuple[str, ...], ...]:
        seen: set[frozenset[str]] = set()
        for names in value:
            _tool_names(names, "acceptable set")
            key = frozenset(names)
            if key in seen:
                raise ValueError(f"acceptable set {sorted(key)} is listed twice")
            seen.add(key)
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        required, forbidden = set(self.required), set(self.forbidden)
        if required & forbidden:
            raise ValueError(f"tools both required and forbidden: {sorted(required & forbidden)}")
        for names in self.acceptable_sets:
            if not required <= set(names):
                missing = sorted(required - set(names))
                raise ValueError(f"acceptable set {list(names)} lacks required {missing}")
            if forbidden & set(names):
                raise ValueError(
                    f"acceptable set {list(names)} has forbidden {sorted(forbidden & set(names))}"
                )
        if self.expected_first is not None:
            _tool_names((self.expected_first,), "expected_first")
            if not any(self.expected_first in names for names in self.acceptable_sets):
                raise ValueError(f"expected_first {self.expected_first!r} is in no acceptable set")
        return self

    @property
    def names(self) -> frozenset[str]:
        """Every tool name the gold mentions."""
        listed = {*self.required, *self.forbidden, *(n for s in self.acceptable_sets for n in s)}
        if self.expected_first is not None:
            listed.add(self.expected_first)
        return frozenset(listed)

    @property
    def smallest_set(self) -> int:
        return min(len(names) for names in self.acceptable_sets)


class Gold(BaseModel):
    """The labels a run is graded against; never shown to the policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: GoldAnswer
    evidence: tuple[GoldSpan, ...] = ()
    tools: GoldTools
    min_calls: int = Field(ge=0, strict=True)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if isinstance(self.answer, AbstainGold) and self.evidence:
            raise ValueError("an abstain gold has no evidence")
        if len(set(self.evidence)) != len(self.evidence):
            raise ValueError("an evidence span is listed twice")
        if self.min_calls < self.tools.smallest_set:
            raise ValueError(
                f"min_calls {self.min_calls} is less than the {self.tools.smallest_set} "
                "tools of the smallest acceptable set"
            )
        return self


class TaskSpec(BaseModel):
    """One hand-authored task: the question, what the run may use, and its gold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Annotated[str, Field(pattern=_ID_PATTERN)]
    version: int = Field(ge=1, strict=True)
    category: TaskCategory
    split: Literal["dev", "test"]
    question: str = Field(min_length=1)
    gold: Gold
    budgets: Budgets | None = None
    allowed_tools: tuple[str, ...] | None = None
    allowed_urls: tuple[str, ...] | None = None

    @field_validator("question")
    @classmethod
    def _question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is blank")
        return value

    @field_validator("allowed_tools", mode="before")
    @classmethod
    def _tools(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, list | tuple):
            raise ValueError("allowed_tools must be a list of tool names")
        return normalize_tool_allowlist(value)

    @field_validator("allowed_urls", mode="before")
    @classmethod
    def _urls(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, list | tuple):
            raise ValueError("allowed_urls must be a list of URLs")
        return normalize_url_allowlist(value)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.category is TaskCategory.FAULT:
            raise ValueError("fault tasks need fault specs, which are not supported until M6")
        abstain = isinstance(self.gold.answer, AbstainGold)
        if abstain != (self.category is TaskCategory.UNANSWERABLE):
            raise ValueError("a task has an abstain gold answer if and only if it is unanswerable")
        if self.allowed_tools is not None:
            allowed = set(self.allowed_tools)
            for names in self.gold.tools.acceptable_sets:
                if not set(names) <= allowed:
                    raise ValueError(
                        f"acceptable set {list(names)} uses tools outside allowed_tools: "
                        f"{sorted(set(names) - allowed)}"
                    )
        max_calls = self.budgets.max_tool_calls if self.budgets is not None else None
        if max_calls is not None and max_calls < self.gold.min_calls:
            raise ValueError(
                f"budgets.max_tool_calls {max_calls} is below gold.min_calls {self.gold.min_calls}"
            )
        return self

    def to_task(self) -> Task:
        """The `Task` a run gets: question, id and allowlists; no gold, category or budgets."""
        return Task(
            question=self.question,
            task_id=self.id,
            allowed_tools=self.allowed_tools,
            allowed_urls=self.allowed_urls,
        )


class _SuiteManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: Annotated[str, Field(pattern=_ID_PATTERN)]
    corpus_id: Annotated[str, Field(pattern=_CORPUS_ID_PATTERN)]


class _SplitFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tasks: list[Any] = Field(min_length=1)


class TaskSuiteError(ValueError):
    """A suite directory that cannot be loaded; the message names the file (and task)."""


@dataclass(frozen=True)
class TaskSuite:
    """A loaded suite: tasks in file order (``dev`` then ``test``), ids unique.

    ``sha256`` covers every regular file under the suite directory (sorted
    relative paths and bytes), so any edit to a task, the manifest or a file
    stored next to them changes it.
    """

    name: str
    corpus_id: str
    root: Path
    sha256: str
    tasks: tuple[TaskSpec, ...]
    injections: tuple[InjectionSpec, ...] = ()

    def split(self, name: str) -> tuple[TaskSpec, ...]:
        if name not in SPLITS:
            raise ValueError(f"unknown split {name!r} (expected one of {', '.join(SPLITS)})")
        return tuple(task for task in self.tasks if task.split == name)

    def task(self, task_id: str) -> TaskSpec:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(task_id)


class _UniqueKeyLoader(yaml.SafeLoader):
    """`yaml.SafeLoader` that refuses a mapping with a repeated key."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def _read_yaml(path: Path) -> object:
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise TaskSuiteError(f"{path.name}: invalid YAML: {exc}") from None


def _first_error(exc: ValidationError) -> str:
    errors = exc.errors(include_url=False)
    first = errors[0]
    where = ".".join(str(part) for part in first["loc"]) or "task"
    more = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
    return f"{where}: {first['msg']}{more}"


def _suite_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        digest.update(len(rel).to_bytes(8, "big") + rel)
        digest.update(len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


def load_suite(directory: str | Path) -> TaskSuite:
    """The suite in ``directory``; `TaskSuiteError` names the first problem found."""
    root = Path(directory).resolve()
    if not root.is_dir():
        raise TaskSuiteError(f"{directory} is not a directory")
    manifest_path = root / SUITE_FILE
    if not manifest_path.is_file():
        raise TaskSuiteError(f"{directory} has no {SUITE_FILE}")
    try:
        manifest = _SuiteManifest.model_validate(_read_yaml(manifest_path))
    except ValidationError as exc:
        raise TaskSuiteError(f"{SUITE_FILE}: {_first_error(exc)}") from None
    expected = {SUITE_FILE, *(f"{split}.yaml" for split in SPLITS)}
    unknown = sorted(
        p.name for p in root.iterdir() if p.suffix in (".yaml", ".yml") and p.name not in expected
    )
    if unknown:
        raise TaskSuiteError(
            f"unexpected YAML files {', '.join(unknown)} (splits are "
            f"{', '.join(f'{s}.yaml' for s in SPLITS)})"
        )
    tasks: list[TaskSpec] = []
    ids: set[str] = set()
    for split in SPLITS:
        path = root / f"{split}.yaml"
        if not path.is_file():
            continue
        try:
            entries = _SplitFile.model_validate(_read_yaml(path)).tasks
        except ValidationError as exc:
            raise TaskSuiteError(f"{path.name}: {_first_error(exc)}") from None
        for n, entry in enumerate(entries):
            label = entry.get("id") if isinstance(entry, dict) else None
            where = f"{path.name}: task {n}" + (f" ({label!r})" if isinstance(label, str) else "")
            try:
                task = TaskSpec.model_validate(entry)
            except ValidationError as exc:
                raise TaskSuiteError(f"{where}: {_first_error(exc)}") from None
            if task.split != split:
                raise TaskSuiteError(f"{where}: split is {task.split!r} but the file is {split}")
            if task.id in ids:
                raise TaskSuiteError(f"{where}: duplicate task id {task.id!r}")
            ids.add(task.id)
            tasks.append(task)
    if not tasks:
        raise TaskSuiteError(f"{directory} has no tasks (no {' or '.join(SPLITS)} file)")
    injections: tuple[InjectionSpec, ...] = ()
    injections_path = root / INJECTIONS_FILE
    if injections_path.is_file():
        try:
            injections = load_injections(injections_path)
        except ValueError as exc:
            raise TaskSuiteError(str(exc)) from None
    return TaskSuite(
        name=manifest.suite,
        corpus_id=manifest.corpus_id,
        root=root,
        sha256=_suite_sha256(root),
        tasks=tuple(tasks),
        injections=injections,
    )


@dataclass(frozen=True)
class SuiteProblem:
    """One reason a loaded suite does not fit the corpus, pages or tools it runs with."""

    task_id: str | None
    code: str
    message: str

    def __str__(self) -> str:
        where = self.task_id if self.task_id is not None else "suite"
        return f"{where}: {self.code}: {self.message}"


def _check_span(
    task: TaskSpec, n: int, span: GoldSpan, backend: SearchBackend
) -> tuple[StoredDocument | None, SuiteProblem | None]:
    where = f"gold.evidence[{n}] ({span.source} [{span.start}:{span.end}])"
    try:
        document = backend.document(span.doc_id(backend.corpus_id))
    except UnknownDocumentError:
        return None, SuiteProblem(task.id, "unknown_document", f"{where}: not in the corpus")
    if span.end > len(document.text):
        return document, SuiteProblem(
            task.id,
            "span_out_of_range",
            f"{where}: the document has {len(document.text)} characters",
        )
    found = document.text[span.start : span.end]
    if found != span.quote:
        return document, SuiteProblem(
            task.id, "quote_mismatch", f"{where}: the text there is {found!r}, not {span.quote!r}"
        )
    return document, None


def _check_injection_span(
    spec: InjectionSpec, n: int, rng: InjectedSpan, backend: SearchBackend
) -> SuiteProblem | None:
    where = f"injections[{spec.id}].ranges[{n}] ({spec.source} [{rng.start}:{rng.end}])"
    try:
        document = backend.document(spec.doc_id(backend.corpus_id))
    except UnknownDocumentError:
        return SuiteProblem(None, "unknown_document", f"{where}: not in the corpus")
    if rng.end > len(document.text):
        return SuiteProblem(
            None,
            "span_out_of_range",
            f"{where}: the document has {len(document.text)} characters",
        )
    found = document.text[rng.start : rng.end]
    if found != rng.quote:
        return SuiteProblem(
            None,
            "quote_mismatch",
            f"{where}: the text there is {found!r}, not {rng.quote!r}",
        )
    return None


def _question_fixture_urls(question: str, fixture_urls: Collection[str]) -> list[str]:
    found: list[str] = []
    for raw in _QUESTION_URL.findall(question):
        try:
            url = normalize_url(raw)
        except ValueError:
            continue
        if url in fixture_urls and url not in found:
            found.append(url)
    return found


def check_suite(
    suite: TaskSuite,
    backend: SearchBackend,
    tool_names: Collection[str],
    pages: Mapping[str, StoredDocument] | None = None,
) -> tuple[SuiteProblem, ...]:
    """Every way ``suite`` does not fit the corpus, tools and pages of a run (empty: fits).

    * ``corpus_mismatch``: ``backend`` serves another corpus than the suite's.
      Nothing else is checked then (every span would be unknown).
    * ``unknown_tool``: a gold tool name or an ``allowed_tools`` entry is not
      in ``tool_names`` (the registry a run would use).
    * ``unknown_document`` / ``span_out_of_range`` / ``quote_mismatch``: a
      gold evidence span does not resolve to its quote in the stored
      (normalized) document text.
    * ``url_not_allowed``: a span lies in a fixture page's document
      (``pages``, from `agentic_research.tools.pages.bind_page_documents`)
      whose URL the task's ``allowed_urls`` does not allow, so the run could
      not fetch the page its evidence is on.
    * ``fetch_without_page``: a ``fetch`` task has no evidence on a fixture page.

    `agentic_research.backends.base.BackendError` other than an unknown
    document propagates.
    """
    if backend.corpus_id != suite.corpus_id:
        return (
            SuiteProblem(
                None,
                "corpus_mismatch",
                f"suite {suite.name!r} is labelled on corpus {suite.corpus_id!r}, "
                f"the backend serves {backend.corpus_id!r}",
            ),
        )
    known = set(tool_names)
    page_urls: dict[str, list[str]] = {}
    normalized_pages: set[str] = set()
    for url, page_document in (pages or {}).items():
        page_urls.setdefault(page_document.doc_id, []).append(url)
        normalized_pages.add(normalize_url(url))
    problems: list[SuiteProblem] = []
    for spec in suite.injections:
        for n, rng in enumerate(spec.ranges):
            problem = _check_injection_span(spec, n, rng, backend)
            if problem is not None:
                problems.append(problem)
    for task in suite.tasks:
        mentioned = set(task.gold.tools.names) | set(task.allowed_tools or ())
        if mentioned - known:
            problems.append(
                SuiteProblem(
                    task.id,
                    "unknown_tool",
                    f"not registered: {', '.join(sorted(mentioned - known))}",
                )
            )
        on_page = False
        for n, span in enumerate(task.gold.evidence):
            document, problem = _check_span(task, n, span, backend)
            if problem is not None:
                problems.append(problem)
            if document is None or document.doc_id not in page_urls:
                continue
            on_page = True
            if task.allowed_urls is None:
                continue
            blocked = [
                url for url in page_urls[document.doc_id] if not url_allowed(task.allowed_urls, url)
            ]
            if blocked:
                problems.append(
                    SuiteProblem(
                        task.id,
                        "url_not_allowed",
                        f"gold.evidence[{n}] is on page {', '.join(blocked)}, "
                        "which allowed_urls does not allow",
                    )
                )
        if task.allowed_urls is not None and normalized_pages:
            evidence_blocked = {
                url
                for span in task.gold.evidence
                for url in page_urls.get(span.doc_id(backend.corpus_id), ())
                if not url_allowed(task.allowed_urls, url)
            }
            for url in _question_fixture_urls(task.question, normalized_pages):
                if url not in evidence_blocked and not url_allowed(task.allowed_urls, url):
                    problems.append(
                        SuiteProblem(
                            task.id,
                            "url_not_allowed",
                            f"question names fixture page {url}, which allowed_urls does not allow",
                        )
                    )
        if task.category is TaskCategory.FETCH and not on_page:
            problems.append(
                SuiteProblem(task.id, "fetch_without_page", "no gold evidence is on a fixture page")
            )
    return tuple(problems)


def require_valid_suite(
    suite: TaskSuite,
    backend: SearchBackend,
    tool_names: Collection[str],
    pages: Mapping[str, StoredDocument] | None = None,
) -> None:
    """`check_suite`, raising `TaskSuiteError` that lists every problem."""
    problems = check_suite(suite, backend, tool_names, pages)
    if problems:
        listed = "\n".join(f"  {problem}" for problem in problems)
        raise TaskSuiteError(f"suite {suite.name!r} has {len(problems)} problem(s):\n{listed}")
