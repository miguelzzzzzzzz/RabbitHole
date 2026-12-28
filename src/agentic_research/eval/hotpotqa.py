"""HotpotQA loader: seeded stratified splits, pooled corpus and a format-2 index.

The sample command writes hotpotqa_ids.v1.dev.txt and hotpotqa_ids.v1.test.txt.
The build command builds suite/ (tasks and corpus) and index/ from those lists.

Paragraphs are deduplicated by (title, text). CitationNeeded also drops
documents with identical normalized text, so paragraphs that normalize to the
same text share one document; the manifest lists every title it stands for.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
import tempfile
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rag_engine.chunking import chunk_documents
from rag_engine.config import ChunkingConfig, IngestionConfig
from rag_engine.ingestion import ingest_path
from rag_engine.ingestion.normalize import normalize_text
from rag_engine.retrieval import DenseRetriever, HashingEmbedder, LexicalRetriever, save_index

from agentic_research.backends.base import make_doc_id
from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.eval.answers import TextGold
from agentic_research.eval.hotpotqa_download import HotpotError, Source, read_verified
from agentic_research.eval.tasks import (
    Gold,
    GoldSpan,
    GoldTools,
    TaskCategory,
    TaskSpec,
    load_suite,
    require_valid_suite,
)
from agentic_research.tools.builtin import research_registry

CORPUS_ID: Final = "rabbithole-hotpotqa"
DEFAULT_SEED: Final = 20261228
DEFAULT_IDS: Final = Path("evals/data")
Split = Literal["dev", "test"]
SPLITS: Final[tuple[Split, ...]] = ("dev", "test")
ATTRIBUTION: Final = (
    "HotpotQA (Yang et al., 2018), https://hotpotqa.github.io/, CC BY-SA 4.0 "
    "(https://creativecommons.org/licenses/by-sa/4.0/). "
    "Converted to a pooled corpus and task suite; text normalized by CitationNeeded."
)

_ID = re.compile(r"[0-9a-f]{24}")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE_WS = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")
_TRAILING_WS = re.compile(r"[ \t]+\n")
_MANY_NEWLINES = re.compile(r"\n{3,}")


class Question(BaseModel):
    """One HotpotQA question in the original JSON format."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, populate_by_name=True)

    id: Annotated[str, Field(alias="_id", pattern=r"^[0-9a-f]{24}$")]
    question: str
    answer: str
    type: Literal["bridge", "comparison"]
    level: Literal["easy", "medium", "hard"]
    supporting_facts: list[tuple[str, int]]
    context: list[tuple[str, list[str]]]


def _columns(value: Mapping[str, Any], first: str, second: str) -> list[list[Any]]:
    left, right = value[first], value[second]
    if not isinstance(left, list) or not isinstance(right, list):
        raise TypeError(f"{first} and {second} must be lists")
    return [[a, b] for a, b in zip(left, right, strict=True)]


def _parquet_rows(data: bytes) -> list[Any]:
    try:
        pa: Any = importlib.import_module("pyarrow")
        pq: Any = importlib.import_module("pyarrow.parquet")
    except ImportError:
        raise HotpotError(
            'reading HotpotQA Parquet needs pyarrow; install with pip install -e ".[hotpot]"'
        ) from None
    try:
        rows: list[Any] = pq.read_table(pa.BufferReader(data)).to_pylist()
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise HotpotError(f"cannot read HotpotQA Parquet: {exc}") from None
    converted: list[Any] = []
    for n, row in enumerate(rows):
        try:
            facts = row["supporting_facts"]
            context = row["context"]
            if not isinstance(facts, dict) or not isinstance(context, dict):
                raise TypeError("supporting_facts and context must be structs")
            item = {
                "_id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "type": row["type"],
                "level": row["level"],
                "supporting_facts": _columns(facts, "title", "sent_id"),
                "context": _columns(context, "title", "sentences"),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise HotpotError(f"Parquet row {n}: malformed HotpotQA record: {exc}") from None
        converted.append(item)
    return converted


def parse_questions(data: bytes, fmt: Literal["parquet", "json"]) -> tuple[Question, ...]:
    """Parse and validate HotpotQA records; ids must be unique."""
    rows: Any
    if fmt == "parquet":
        rows = _parquet_rows(data)
    else:
        try:
            rows = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HotpotError(f"cannot read HotpotQA JSON: {exc}") from None
    if not isinstance(rows, list):
        raise HotpotError("HotpotQA data must be a list of questions")
    if not rows:
        raise HotpotError("HotpotQA data is empty")
    questions: list[Question] = []
    seen: set[str] = set()
    for n, row in enumerate(rows):
        try:
            # JSON validation accepts arrays for tuple fields while staying strict.
            question = Question.model_validate_json(json.dumps(row), strict=True)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValidationError):
                first = exc.errors(include_url=False)[0]
                where = ".".join(str(p) for p in first["loc"])
                detail = f"{where}: {first['msg']}"
            else:
                detail = str(exc)
            raise HotpotError(f"HotpotQA record {n}: {detail}") from None
        if question.id in seen:
            raise HotpotError(f"duplicate HotpotQA question id {question.id}")
        seen.add(question.id)
        questions.append(question)
    return tuple(questions)


def load_questions(path: Path) -> tuple[tuple[Question, ...], Source]:
    """Load a downloaded file after verifying it against the pinned checksums."""
    data, source = read_verified(path)
    return parse_questions(data, source.format), source


Stratum = tuple[str, str]


def _allocate(counts: Mapping[Stratum, int], n: int) -> dict[Stratum, int]:
    """Proportional allocation by largest remainder; ties go to the sorted stratum."""
    total = sum(counts.values())
    allocation = {key: n * count // total for key, count in counts.items()}
    remaining = n - sum(allocation.values())
    order = sorted(counts, key=lambda key: (-(n * counts[key] % total), key))
    for key in order[:remaining]:
        allocation[key] += 1
    return allocation


def sample_splits(
    questions: Sequence[Question], *, dev: int, test: int, seed: int = DEFAULT_SEED
) -> dict[Split, tuple[str, ...]]:
    """Disjoint dev/test samples, each stratified by (type, level).

    Within a stratum, questions are ordered by sha256 of the seed and the id,
    so the result does not depend on input order or on a random-number library.
    """
    if dev < 1 or test < 1:
        raise HotpotError("dev and test sample sizes must both be at least 1")
    if dev + test > len(questions):
        raise HotpotError(f"requested {dev + test} questions but the dataset has {len(questions)}")
    strata: dict[Stratum, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for q in questions:
        if q.id in seen:
            raise HotpotError(f"duplicate HotpotQA question id {q.id}")
        seen.add(q.id)
        strata[(q.type, q.level)].append(q.id)
    counts = {key: len(ids) for key, ids in strata.items()}
    dev_alloc = _allocate(counts, dev)
    test_alloc = _allocate(counts, test)
    chosen: dict[Split, list[str]] = {"dev": [], "test": []}
    for key in sorted(strata):
        ids = sorted(
            strata[key],
            key=lambda i: (hashlib.sha256(f"{seed}:{i}".encode()).hexdigest(), i),
        )
        a, b = dev_alloc[key], test_alloc[key]
        if a + b > len(ids):
            raise HotpotError(
                f"stratum {key[0]}/{key[1]} has {len(ids)} questions; "
                f"the requested splits need {a + b}"
            )
        chosen["dev"].extend(ids[:a])
        chosen["test"].extend(ids[a : a + b])
    return {split: tuple(sorted(chosen[split])) for split in SPLITS}


def ids_path(directory: Path, split: Split) -> Path:
    return directory / f"hotpotqa_ids.v1.{split}.txt"


def write_ids(
    directory: Path, splits: Mapping[Split, Sequence[str]], *, seed: int, source: Source
) -> list[Path]:
    """Write both ID lists; refuse to overwrite either existing list."""
    paths = [ids_path(directory, split) for split in SPLITS]
    for path in paths:
        if path.exists() or path.is_symlink():
            raise HotpotError(f"{path} already exists; refusing to overwrite fixed ID lists")
    directory.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        for split, path in zip(SPLITS, paths, strict=True):
            header = (
                f"# HotpotQA distractor validation; split={split}; seed={seed}; "
                f"source={source.name}; sha256={source.sha256}\n"
            )
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                created.append(path)
                handle.write(header + "".join(f"{i}\n" for i in splits[split]))
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return paths


def read_ids(directory: Path) -> dict[Split, tuple[str, ...]]:
    """Read both ID lists and check that they are non-empty, unique and disjoint."""
    result: dict[Split, tuple[str, ...]] = {}
    seen: dict[str, str] = {}
    for split in SPLITS:
        path = ids_path(directory, split)
        ids: list[str] = []
        for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if _ID.fullmatch(line) is None:
                raise HotpotError(f"{path}:{n}: invalid HotpotQA id {line!r}")
            if line in seen:
                raise HotpotError(f"{path}:{n}: duplicate id {line} (already in {seen[line]})")
            seen[line] = split
            ids.append(line)
        if not ids:
            raise HotpotError(f"{path}: no question ids")
        result[split] = tuple(ids)
    return result


# A normalized character and the [start, end) range of the original text it came from.
_Tracked = tuple[str, int, int]


def _starts_segment(ch: str) -> bool:
    first = unicodedata.normalize("NFKC", ch)[0]
    cp = ord(first)
    # Hangul vowels and trailing consonants compose with the preceding jamo.
    if 0x1160 <= cp <= 0x11FF or 0xD7B0 <= cp <= 0xD7FF:
        return False
    return unicodedata.combining(first) == 0 and not unicodedata.category(first).startswith("M")


def _substitute(
    chars: list[_Tracked], pattern: re.Pattern[str], replacement: str
) -> list[_Tracked]:
    text = "".join(c[0] for c in chars)
    out: list[_Tracked] = []
    cursor = 0
    for match in pattern.finditer(text):
        a, b = match.span()
        out.extend(chars[cursor:a])
        out.extend((r, chars[a][1], chars[b - 1][2]) for r in replacement)
        cursor = b
    out.extend(chars[cursor:])
    return out


def _tracked_normalize(text: str) -> list[_Tracked]:
    """Apply CitationNeeded's normalization while tracking original character ranges."""
    if "\x00" in text:
        raise HotpotError("HotpotQA paragraph contains a NUL character")
    chars: list[_Tracked] = []
    start = 0
    for end in range(1, len(text) + 1):
        if end < len(text) and not _starts_segment(text[end]):
            continue
        segment = unicodedata.normalize("NFKC", text[start:end])
        chars.extend((c, start, end) for c in segment)
        start = end

    lines: list[_Tracked] = []
    i = 0
    while i < len(chars):
        c, a, b = chars[i]
        if c == "\r":
            if i + 1 < len(chars) and chars[i + 1][0] == "\n":
                b = chars[i + 1][2]
                i += 1
            lines.append(("\n", a, b))
        else:
            lines.append((c, a, b))
        i += 1
    chars = _substitute(lines, _CONTROL, "")
    chars = _substitute(chars, _INLINE_WS, " ")
    chars = _substitute(chars, _TRAILING_WS, "\n")
    chars = _substitute(chars, _MANY_NEWLINES, "\n\n")
    joined = "".join(c[0] for c in chars)
    left = len(joined) - len(joined.lstrip())
    right = len(joined.rstrip())
    chars = chars[left:right]
    normalized = "".join(c[0] for c in chars)
    if normalized != normalize_text(text):
        raise HotpotError("cannot map sentence offsets through CitationNeeded normalization")
    return chars


@dataclass(frozen=True)
class Paragraph:
    source: str
    title: str
    text: str
    #: One (start, end) per original sentence, or None when nothing of it remains.
    sentences: tuple[tuple[int, int] | None, ...]

    @property
    def doc_id(self) -> str:
        return make_doc_id(CORPUS_ID, self.source)


def paragraph_source(title: str, text: str) -> str:
    key = json.dumps([title, text], ensure_ascii=False, separators=(",", ":"))
    return f"p-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}.md"


def make_paragraph(title: str, sentences: Sequence[str]) -> Paragraph:
    """Map each sentence of a paragraph into its normalized concatenated text."""
    raw = "".join(sentences)
    try:
        raw.encode("utf-8")
        source = paragraph_source(title, raw)
    except UnicodeEncodeError:
        raise HotpotError(f"paragraph {title!r} is not valid Unicode text") from None
    chars = _tracked_normalize(raw)
    text = "".join(c[0] for c in chars)
    owner: list[int] = []
    for n, sentence in enumerate(sentences):
        owner.extend([n] * len(sentence))
    bounds: list[list[int] | None] = [None] * len(sentences)
    for pos, (_, a, b) in enumerate(chars):
        for n in range(owner[a], owner[b - 1] + 1):
            current = bounds[n]
            if current is None:
                bounds[n] = [pos, pos + 1]
            else:
                current[1] = pos + 1
    spans: list[tuple[int, int] | None] = []
    for sentence, bound in zip(sentences, bounds, strict=True):
        if bound is None or not sentence.strip():
            spans.append(None)
            continue
        a, b = bound
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        spans.append((a, b) if a < b else None)
    return Paragraph(source=source, title=title, text=text, sentences=tuple(spans))


@dataclass
class Corpus:
    #: Documents written to the corpus, by source path.
    documents: dict[str, Paragraph] = field(default_factory=dict)
    #: Every non-empty (title, concatenated text) -> the document that stores it.
    lookup: dict[tuple[str, str], Paragraph] = field(default_factory=dict)
    titles: dict[str, list[str]] = field(default_factory=dict)
    empty: list[str] = field(default_factory=list)


def _context(q: Question) -> dict[str, list[str]]:
    context: dict[str, list[str]] = {}
    for title, sentences in q.context:
        if title in context and context[title] != sentences:
            raise HotpotError(f"question {q.id}: conflicting context paragraphs titled {title!r}")
        context[title] = sentences
    return context


def build_corpus(questions: Sequence[Question]) -> Corpus:
    unique: dict[tuple[str, str], list[str]] = {}
    for q in questions:
        for title, sentences in _context(q).items():
            # Sentences are mapped per question in make_task, so differing
            # sentence boundaries of the same text do not lose information.
            unique.setdefault((title, "".join(sentences)), sentences)
    corpus = Corpus()
    by_text: dict[str, Paragraph] = {}
    for key in sorted(unique):
        title = key[0]
        paragraph = make_paragraph(title, unique[key])
        if not paragraph.text:
            corpus.empty.append(title)
            continue
        canonical = by_text.get(paragraph.text)
        if canonical is None:
            if paragraph.source in corpus.documents:
                raise HotpotError(f"paragraph path collision: {paragraph.source}")
            canonical = paragraph
            by_text[paragraph.text] = paragraph
            corpus.documents[paragraph.source] = paragraph
            corpus.titles[paragraph.source] = []
        corpus.lookup[key] = canonical
        if title not in corpus.titles[canonical.source]:
            corpus.titles[canonical.source].append(title)
    return corpus


@dataclass(frozen=True)
class Unresolved:
    task_id: str
    title: str
    sent_id: int
    reason: Literal["missing_title", "missing_sentence", "empty_sentence"]


def make_task(q: Question, split: Split, corpus: Corpus) -> tuple[TaskSpec, list[Unresolved]]:
    context = _context(q)
    evidence: list[GoldSpan] = []
    unresolved: list[Unresolved] = []
    mapped: dict[str, Paragraph] = {}
    for title, sent_id in q.supporting_facts:
        if title not in context:
            unresolved.append(Unresolved(q.id, title, sent_id, "missing_title"))
            continue
        sentences = context[title]
        if not 0 <= sent_id < len(sentences):
            unresolved.append(Unresolved(q.id, title, sent_id, "missing_sentence"))
            continue
        if title not in mapped:
            mapped[title] = make_paragraph(title, sentences)
        bound = mapped[title].sentences[sent_id]
        if bound is None:
            unresolved.append(Unresolved(q.id, title, sent_id, "empty_sentence"))
            continue
        document = corpus.lookup[(title, "".join(sentences))]
        a, b = bound
        span = GoldSpan(source=document.source, start=a, end=b, quote=document.text[a:b])
        if span not in evidence:
            evidence.append(span)
    tools = GoldTools(
        required=("search_corpus",),
        acceptable_sets=(("search_corpus",), ("search_corpus", "read_document")),
        expected_first="search_corpus",
    )
    try:
        task = TaskSpec(
            id=q.id,
            version=1,
            category=TaskCategory.MULTI_HOP,
            split=split,
            question=q.question,
            gold=Gold(
                answer=TextGold(answer=q.answer),
                evidence=tuple(evidence),
                tools=tools,
                min_calls=max(1, len({span.source for span in evidence})),
            ),
            allowed_tools=("search_corpus", "read_document"),
        )
    except ValidationError as exc:
        first = exc.errors(include_url=False)[0]
        raise HotpotError(f"question {q.id}: invalid task: {first['msg']}") from None
    return task, unresolved


def _write(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _yaml(value: object) -> str:
    return yaml.safe_dump(value, allow_unicode=True, sort_keys=False, width=1000)


def build(
    questions: Sequence[Question],
    splits: Mapping[Split, Sequence[str]],
    out: Path,
    *,
    source: Source | None = None,
) -> dict[str, Any]:
    """Build corpus, task suite and offline hashing index into a new directory."""
    if out.exists() or out.is_symlink():
        raise HotpotError(f"{out} already exists; choose a new output directory")
    by_id = {q.id: q for q in questions}
    selected: list[tuple[Split, Question]] = []
    seen: set[str] = set()
    for split in SPLITS:
        ids = splits.get(split, ())
        if not ids:
            raise HotpotError(f"the {split} split is empty")
        for i in ids:
            if i in seen:
                raise HotpotError(f"duplicate selected id {i}")
            seen.add(i)
            if i not in by_id:
                raise HotpotError(f"selected id {i} is not in the dataset")
            selected.append((split, by_id[i]))
    corpus = build_corpus([q for _, q in selected])
    if not corpus.documents:
        raise HotpotError("the selected questions contain no corpus text")
    tasks: dict[Split, list[TaskSpec]] = {"dev": [], "test": []}
    unresolved: list[Unresolved] = []
    for split, q in selected:
        task, missing = make_task(q, split, corpus)
        tasks[split].append(task)
        unresolved.extend(missing)

    manifest: dict[str, Any] = {
        "corpus_id": CORPUS_ID,
        "attribution": ATTRIBUTION,
        "source": None
        if source is None
        else {"name": source.name, "url": source.url, "sha256": source.sha256},
        "splits": {split: [t.id for t in tasks[split]] for split in SPLITS},
        "documents": [
            {
                "source": path,
                "doc_id": corpus.documents[path].doc_id,
                "titles": corpus.titles[path],
            }
            for path in sorted(corpus.documents)
        ],
        "empty_paragraphs": corpus.empty,
        "unresolved_supporting_facts": [
            {"task_id": u.task_id, "title": u.title, "sent_id": u.sent_id, "reason": u.reason}
            for u in unresolved
        ],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hotpotqa-", dir=out.parent) as tmp:
        staging = Path(tmp) / "build"
        suite_dir = staging / "suite"
        corpus_dir = suite_dir / "corpus"
        corpus_dir.mkdir(parents=True)
        for path, paragraph in sorted(corpus.documents.items()):
            front = yaml.safe_dump(
                {"title": paragraph.title},
                allow_unicode=False,
                default_style='"',
                width=1_000_000,
            )
            _write(corpus_dir / path, f"---\n{front}---\n{paragraph.text}")
        _write(suite_dir / "suite.yaml", _yaml({"suite": "hotpotqa-v1", "corpus_id": CORPUS_ID}))
        for split in SPLITS:
            entries = [t.model_dump(mode="json", exclude_none=True) for t in tasks[split]]
            _write(suite_dir / f"{split}.yaml", _yaml({"tasks": entries}))
        _write(suite_dir / "manifest.json", _json(manifest))

        report = ingest_path(corpus_dir, IngestionConfig(corpus_id=CORPUS_ID))
        if report.skipped:
            skipped = "; ".join(f"{s.source}: {s.reason}" for s in report.skipped)
            raise HotpotError(f"CitationNeeded skipped corpus files: {skipped}")
        actual = {d.source: d for d in report.documents}
        if set(actual) != set(corpus.documents):
            raise HotpotError("ingested corpus documents differ from the generated corpus")
        for path, paragraph in corpus.documents.items():
            document = actual[path]
            if document.text != paragraph.text or document.doc_id != paragraph.doc_id:
                raise HotpotError(f"{path}: ingested text or document id differs from the mapping")
        chunks = chunk_documents(report.documents, ChunkingConfig())
        dense = DenseRetriever(HashingEmbedder())
        lexical = LexicalRetriever()
        dense.index(chunks)
        lexical.index(chunks)
        save_index(staging / "index", dense, lexical, report.documents)
        backend = RagEngineBackend(staging / "index", corpus_id=CORPUS_ID)
        require_valid_suite(load_suite(suite_dir), backend, research_registry(backend).names)
        if out.exists() or out.is_symlink():
            raise HotpotError(f"{out} already exists; choose a new output directory")
        staging.rename(out)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample and build the HotpotQA evaluation suite.")
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample", help="write seeded stratified dev/test ID lists")
    sample.add_argument("--data", type=Path, required=True)
    sample.add_argument("--dev", type=int, required=True)
    sample.add_argument("--test", type=int, required=True)
    sample.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sample.add_argument("--out", type=Path, default=DEFAULT_IDS)
    builder = sub.add_parser("build", help="build the corpus, task suite and index")
    builder.add_argument("--data", type=Path, required=True)
    builder.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    builder.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        questions, source = load_questions(args.data)
        if args.command == "sample":
            splits = sample_splits(questions, dev=args.dev, test=args.test, seed=args.seed)
            for path in write_ids(args.out, splits, seed=args.seed, source=source):
                print(path)
        else:
            splits = read_ids(args.ids)
            manifest = build(questions, splits, args.out, source=source)
            missing = len(manifest["unresolved_supporting_facts"])
            if missing:
                print(
                    f"warning: {missing} supporting fact(s) could not be mapped; "
                    f"see {args.out / 'suite' / 'manifest.json'}",
                    file=sys.stderr,
                )
            print(
                f"built {args.out}: {len(splits['dev'])} dev, {len(splits['test'])} test, "
                f"{len(manifest['documents'])} documents"
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
