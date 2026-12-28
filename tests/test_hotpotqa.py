"""Offline tests for the HotpotQA download, sampler and corpus builder.

All questions and paragraphs here are synthetic.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rag_engine.ingestion import ingest_path
from rag_engine.ingestion.normalize import normalize_text
from rag_engine.retrieval import save_index
from rag_engine.retrieval.index_store import load_documents

from agentic_research.backends.rag_engine import RagEngineBackend
from agentic_research.eval import hotpotqa as h
from agentic_research.eval import hotpotqa_download as dl
from agentic_research.eval.runner import run_eval
from agentic_research.eval.tasks import load_suite

ROOT = Path(__file__).resolve().parent.parent


def record(
    n: int,
    *,
    kind: str = "bridge",
    level: str = "hard",
    context: list[list[Any]] | None = None,
    facts: list[list[Any]] | None = None,
) -> dict[str, Any]:
    return {
        "_id": f"{n:024x}",
        "question": f"Where was the founder of company {n} born?",
        "answer": "Paris",
        "type": kind,
        "level": level,
        "supporting_facts": facts if facts is not None else [["Alpha", 0]],
        "context": context if context is not None else [["Alpha", ["Alpha is first."]]],
    }


def parse(rows: list[dict[str, Any]]) -> tuple[h.Question, ...]:
    return h.parse_questions(json.dumps(rows).encode(), "json")


def parquet(rows: list[dict[str, Any]]) -> bytes:
    converted = []
    for r in rows:
        item = {k: v for k, v in r.items() if k not in ("_id", "supporting_facts", "context")}
        item["id"] = r["_id"]
        item["supporting_facts"] = {
            "title": [f[0] for f in r["supporting_facts"]],
            "sent_id": [f[1] for f in r["supporting_facts"]],
        }
        item["context"] = {
            "title": [c[0] for c in r["context"]],
            "sentences": [c[1] for c in r["context"]],
        }
        converted.append(item)
    return table_bytes(converted)


def table_bytes(rows: list[dict[str, Any]]) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    return buffer.getvalue()


def source(data: bytes, fmt: str = "json", name: str = "primary") -> dl.Source:
    base = dl.PRIMARY if fmt == "parquet" else dl.FALLBACK
    return replace(
        base,
        name=name,
        url=f"https://example.test/{name}",
        filename=f"{name}.{fmt}",
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
    )


def fixture_questions() -> tuple[h.Question, ...]:
    shared = ["Shared", ["A shared paragraph."]]
    return parse(
        [
            record(
                1,
                context=[
                    ["Alpha", ["Alpha is first."]],
                    ["Beta", ["  The ﬁlm covers 5 km².", "  It  repeats.", " It  repeats."]],
                    shared,
                ],
                facts=[["Alpha", 0], ["Beta", 2], ["Beta", 2]],
            ),
            record(
                2,
                kind="comparison",
                context=[
                    shared,
                    ["Alias", ["Alpha is first."]],
                    ["Beta", ["A different version of Beta."]],
                    ["Empty", ["", "  "]],
                ],
                facts=[
                    ["Alias", 0],
                    ["Beta", 0],
                    ["Missing", 0],
                    ["Shared", 9],
                    ["Empty", 1],
                ],
            ),
            record(3, context=[shared], facts=[]),
        ]
    )


def splits() -> dict[h.Split, tuple[str, ...]]:
    return {"dev": (f"{1:024x}",), "test": (f"{2:024x}", f"{3:024x}")}


# --- download -----------------------------------------------------------------


def test_download_verifies_and_reuses_cache(tmp_path: Path) -> None:
    data = b"primary data"
    src = source(data)
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.path == "/primary":
            return httpx.Response(302, headers={"location": "https://example.test/file"})
        return httpx.Response(200, content=data)

    directory = tmp_path / "data"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        path = dl.download(directory, client=client, sources=(src,))
        assert path.read_bytes() == data
        assert dl.download(directory, client=client, sources=(src,)) == path
    assert requests == ["https://example.test/primary", "https://example.test/file"]
    assert [p.name for p in directory.iterdir()] == [path.name]


@pytest.mark.parametrize("failure", ["timeout", "http"])
def test_download_falls_back_on_network_errors(
    tmp_path: Path, failure: str, capsys: pytest.CaptureFixture[str]
) -> None:
    primary = source(b"primary", "parquet")
    fallback = source(b"fallback", name="fallback")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/primary":
            if failure == "timeout":
                raise httpx.ConnectTimeout("timed out", request=request)
            return httpx.Response(503)
        return httpx.Response(200, content=b"fallback")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        path = dl.download(tmp_path, client=client, sources=(primary, fallback))
        assert path.name == fallback.filename
        assert path.read_bytes() == b"fallback"
        assert dl.download(tmp_path, client=client, sources=(primary, fallback)) == path
    assert "download failed: primary" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == [fallback.filename]


def test_download_reports_all_failed_sources(tmp_path: Path) -> None:
    sources = (source(b"a"), source(b"b", name="fallback"))
    with (
        httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404))) as client,
        pytest.raises(dl.HotpotError, match=r"(?s)could not download HotpotQA.*primary.*fallback"),
    ):
        dl.download(tmp_path, client=client, sources=sources)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"XXXXXXX", "checksum mismatch"),
        (b"short", "checksum mismatch"),
        (b"much too long body", "larger than"),
    ],
)
def test_bad_download_is_not_saved_and_does_not_fall_back(
    tmp_path: Path, body: bytes, message: str
) -> None:
    primary = source(b"primary")
    fallback = source(b"fallback", name="fallback")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, content=body)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(dl.HotpotError, match=message),
    ):
        dl.download(tmp_path, client=client, sources=(primary, fallback))
    assert seen == ["/primary"]
    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_cleans_up(tmp_path: Path) -> None:
    class Broken(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b"pri"
            raise httpx.ReadError("connection lost")

    primary = source(b"primary")
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Broken()))
        ) as client,
        pytest.raises(dl.HotpotError, match="connection lost"),
    ):
        dl.download(tmp_path, client=client, sources=(primary,))
    assert list(tmp_path.iterdir()) == []


def test_corrupt_cache_is_refused(tmp_path: Path) -> None:
    src = source(b"primary")
    path = tmp_path / src.filename
    path.write_bytes(b"corrupt")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("a corrupt cache must not trigger a download")

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(dl.HotpotError, match="does not match a pinned"),
    ):
        dl.download(tmp_path, client=client, sources=(src,))
    assert path.read_bytes() == b"corrupt"


@pytest.mark.parametrize("same", [True, False])
def test_concurrent_download_does_not_overwrite(tmp_path: Path, same: bool) -> None:
    src = source(b"primary")
    other = b"primary" if same else b"different"

    def handler(request: httpx.Request) -> httpx.Response:
        (tmp_path / src.filename).write_bytes(other)
        return httpx.Response(200, content=b"primary")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        if same:
            assert dl.download(tmp_path, client=client, sources=(src,)).read_bytes() == other
        else:
            with pytest.raises(dl.HotpotError, match="does not match"):
                dl.download(tmp_path, client=client, sources=(src,))
    assert (tmp_path / src.filename).read_bytes() == other
    assert len(list(tmp_path.iterdir())) == 1


def test_download_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = b"cached"
    src = source(data)
    (tmp_path / src.filename).write_bytes(data)
    original = dl.download

    def cached(directory: Path) -> Path:
        return original(directory, sources=(src,))

    monkeypatch.setattr(dl, "download", cached)
    assert dl.main(["--dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / src.filename)
    (tmp_path / src.filename).write_bytes(b"bad")
    assert dl.main(["--dir", str(tmp_path)]) == 1
    assert "does not match" in capsys.readouterr().err


def test_default_client_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = source(b"data")
    real = httpx.Client

    def factory(**kwargs: Any) -> httpx.Client:
        return real(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"data")),
            **kwargs,
        )

    monkeypatch.setattr(httpx, "Client", factory)
    assert dl.download(tmp_path, sources=(src,)).read_bytes() == b"data"


# --- parsing and sampling -----------------------------------------------------


def test_parquet_and_json_parse_to_the_same_questions() -> None:
    rows = [record(1), record(2, kind="comparison", level="easy")]
    assert h.parse_questions(parquet(rows), "parquet") == parse(rows)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\xff", "cannot read HotpotQA JSON"),
        (b"{", "cannot read HotpotQA JSON"),
        (b"{}", "must be a list"),
        (b"[]", "is empty"),
        (json.dumps([record(1), record(1)]).encode(), "duplicate HotpotQA"),
        (json.dumps([{**record(1), "_id": "../bad"}]).encode(), "record 0"),
        (json.dumps([{**record(1), "type": "other"}]).encode(), "type"),
        (json.dumps([record(1, facts=[["Alpha", "0"]])]).encode(), "supporting_facts"),
        (json.dumps([{**record(1), "extra": 1}]).encode(), "extra"),
    ],
)
def test_malformed_json_is_refused(data: bytes, message: str) -> None:
    with pytest.raises(dl.HotpotError, match=message):
        h.parse_questions(data, "json")


def test_malformed_parquet_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(dl.HotpotError, match="cannot read HotpotQA Parquet"):
        h.parse_questions(b"not parquet", "parquet")
    with pytest.raises(dl.HotpotError, match="Parquet row 0"):
        h.parse_questions(table_bytes([{"id": "x"}]), "parquet")
    base = {
        "id": f"{1:024x}",
        "question": "q",
        "answer": "a",
        "type": "bridge",
        "level": "hard",
        "supporting_facts": {"title": ["A"], "sent_id": [0]},
        "context": {"title": ["A"], "sentences": [["text"]]},
    }
    for changes in (
        {"context": None},
        {"context": {"title": ["A"], "sentences": None}},
        {"context": {"title": ["A", "B"], "sentences": [["text"]]}},
    ):
        with pytest.raises(dl.HotpotError, match="Parquet row 0"):
            h.parse_questions(table_bytes([{**base, **changes}]), "parquet")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(dl.HotpotError, match=r"needs pyarrow.*\[hotpot\]"):
        h.parse_questions(b"", "parquet")


def population() -> tuple[h.Question, ...]:
    rows = [record(n, kind="bridge", level="hard") for n in range(60)]
    rows += [record(100 + n, kind="comparison", level="hard") for n in range(30)]
    rows += [record(200 + n, kind="comparison", level="easy") for n in range(10)]
    return parse(rows)


def test_sampler_is_deterministic_stratified_and_disjoint() -> None:
    questions = population()
    first = h.sample_splits(questions, dev=10, test=20, seed=7)
    assert first == h.sample_splits(list(reversed(questions)), dev=10, test=20, seed=7)
    assert first != h.sample_splits(questions, dev=10, test=20, seed=8)
    assert not set(first["dev"]) & set(first["test"])
    by_id = {q.id: q for q in questions}

    def counts(split: h.Split) -> Counter[tuple[str, str]]:
        return Counter((by_id[i].type, by_id[i].level) for i in first[split])

    assert counts("dev") == {
        ("bridge", "hard"): 6,
        ("comparison", "hard"): 3,
        ("comparison", "easy"): 1,
    }
    assert counts("test") == {
        ("bridge", "hard"): 12,
        ("comparison", "hard"): 6,
        ("comparison", "easy"): 2,
    }


def test_sampler_can_use_the_whole_dataset_and_rounds_remainders() -> None:
    questions = parse([record(n, kind="bridge" if n < 2 else "comparison") for n in range(3)])
    result = h.sample_splits(questions, dev=1, test=2)
    assert set(result["dev"]) | set(result["test"]) == {q.id for q in questions}


@pytest.mark.parametrize(
    ("dev", "test", "message"),
    [(0, 1, "at least 1"), (1, -1, "at least 1"), (2, 2, "dataset has 3")],
)
def test_sampler_refuses_invalid_sizes(dev: int, test: int, message: str) -> None:
    with pytest.raises(dl.HotpotError, match=message):
        h.sample_splits(fixture_questions(), dev=dev, test=test)


def test_sampler_refuses_duplicates_and_impossible_rounding() -> None:
    q = fixture_questions()
    with pytest.raises(dl.HotpotError, match="duplicate"):
        h.sample_splits([q[0], q[0], q[1]], dev=1, test=1)
    # Two strata of one question each: both single-question splits would take
    # the first stratum after tie-breaking.
    questions = parse([record(1, kind="bridge"), record(2, kind="comparison")])
    with pytest.raises(dl.HotpotError, match="stratum bridge/hard has 1 questions"):
        h.sample_splits(questions, dev=1, test=1)


def test_id_files_round_trip_and_refuse_overwrite(tmp_path: Path) -> None:
    directory = tmp_path / "ids"
    paths = h.write_ids(directory, splits(), seed=3, source=dl.PRIMARY)
    assert h.read_ids(directory) == splits()
    assert "seed=3" in paths[0].read_text()
    before = [p.read_bytes() for p in paths]
    with pytest.raises(dl.HotpotError, match="refusing to overwrite"):
        h.write_ids(directory, splits(), seed=4, source=dl.PRIMARY)
    assert [p.read_bytes() for p in paths] == before


def test_failed_id_write_removes_partial_lists(tmp_path: Path) -> None:
    incomplete: dict[h.Split, tuple[str, ...]] = {"dev": (f"{1:024x}",)}
    with pytest.raises(KeyError):
        h.write_ids(tmp_path, incomplete, seed=3, source=dl.PRIMARY)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("dev", "test", "message"),
    [
        ("not-an-id\n", f"{2:024x}\n", "invalid HotpotQA id"),
        (f"{1:024x}\n{1:024x}\n", f"{2:024x}\n", "duplicate id"),
        (f"{1:024x}\n", f"{1:024x}\n", "already in dev"),
        ("# only a comment\n\n", f"{2:024x}\n", "no question ids"),
    ],
)
def test_invalid_id_files_are_refused(tmp_path: Path, dev: str, test: str, message: str) -> None:
    h.ids_path(tmp_path, "dev").write_text(dev)
    h.ids_path(tmp_path, "test").write_text(test)
    with pytest.raises(dl.HotpotError, match=message):
        h.read_ids(tmp_path)


def test_committed_id_lists_are_fixed_and_disjoint() -> None:
    committed = h.read_ids(ROOT / "evals" / "data")
    assert len(committed["dev"]) == 10
    assert len(committed["test"]) == 20
    for split in h.SPLITS:
        header = h.ids_path(ROOT / "evals" / "data", split).read_text().splitlines()[0]
        assert f"seed={h.DEFAULT_SEED}" in header
        assert dl.PRIMARY.sha256 in header


# --- corpus and spans ---------------------------------------------------------


@pytest.mark.parametrize(
    ("sentences", "text", "expected"),
    [
        (
            ["  First sentence.", " Second  one.\n", "Third."],
            "First sentence. Second one.\nThird.",
            ["First sentence.", "Second one.", "Third."],
        ),
        (
            ["Repeat.", " Repeat.", " Repeat."],
            "Repeat. Repeat. Repeat.",
            ["Repeat.", "Repeat.", "Repeat."],
        ),
        (
            ["ﬁrst\r\n", "\r\n", "\r\n", "last\x01."],
            "first\n\nlast.",
            ["first", None, None, "last."],
        ),
        (
            ["Cafe", "\u0301 opens.", " \u1100\u1161."],
            "Café opens. 가.",
            ["Café", "é opens.", "가."],
        ),
    ],
)
def test_sentence_offsets_in_normalized_text(
    sentences: list[str], text: str, expected: list[str | None]
) -> None:
    p = h.make_paragraph("Title", sentences)
    assert p.text == text
    assert [None if s is None else p.text[s[0] : s[1]] for s in p.sentences] == expected


def test_repeated_sentences_map_to_their_own_occurrences() -> None:
    p = h.make_paragraph("T", ["Same.", " Same.", " Same."])
    assert p.sentences == ((0, 5), (6, 11), (12, 17))


@settings(max_examples=150, deadline=None)
@given(
    st.lists(
        st.text(
            alphabet=st.sampled_from(
                list("abcXYZ019 .-\t\r\n\x01\u00a0\u2003ﬁ²é\u0301\u0308\u1100\u1161\u11a8가😀")
            ),
            max_size=12,
        ),
        min_size=1,
        max_size=6,
    )
)
def test_mapping_matches_citationneeded_normalization(sentences: list[str]) -> None:
    p = h.make_paragraph("T", sentences)
    assert p.text == normalize_text("".join(sentences))
    previous = 0
    for sentence, bound in zip(sentences, p.sentences, strict=True):
        if bound is None:
            continue
        a, b = bound
        assert 0 <= a < b <= len(p.text)
        assert a >= previous
        quote = p.text[a:b]
        assert quote == quote.strip()
        previous = a
        if "".join(sentences).isascii() and sentence.strip():
            # Every word of an ASCII sentence survives normalization unchanged.
            assert quote.split() == sentence.replace(chr(1), "").split()


@pytest.mark.parametrize(
    ("title", "sentences", "message"),
    [
        ("T", ["bad\x00text"], "NUL"),
        ("T", ["bad\ud800"], "not valid Unicode"),
        ("bad\ud800", ["text"], "not valid Unicode"),
    ],
)
def test_invalid_paragraph_text_is_refused(title: str, sentences: list[str], message: str) -> None:
    with pytest.raises(dl.HotpotError, match=message):
        h.make_paragraph(title, sentences)


def test_normalization_disagreement_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(h, "normalize_text", lambda text: text + "changed")
    with pytest.raises(dl.HotpotError, match="cannot map sentence offsets"):
        h.make_paragraph("T", ["text"])


def test_build_writes_deduplicated_corpus_suite_and_pinned_index(tmp_path: Path) -> None:
    out = tmp_path / "first"
    manifest = h.build(fixture_questions(), splits(), out, source=dl.PRIMARY)
    suite = load_suite(out / "suite")
    assert suite.corpus_id == "rabbithole-hotpotqa"
    backend = RagEngineBackend(out / "index", corpus_id="rabbithole-hotpotqa")
    documents = load_documents(out / "index")
    assert len(documents) == 4
    assert {d.title for d in documents} == {"Alias", "Beta", "Shared"}

    alpha = "p-454e151b7aff022d8db7ff9933f2b901.md"
    assert backend.document("46873bac117bd2b1").source == alpha
    entry = next(d for d in manifest["documents"] if d["source"] == alpha)
    assert entry["titles"] == ["Alias", "Alpha"]
    assert manifest["empty_paragraphs"] == ["Empty"]
    assert manifest["source"]["sha256"] == dl.PRIMARY.sha256
    assert "CC BY-SA 4.0" in manifest["attribution"]
    assert json.loads((out / "suite" / "manifest.json").read_text()) == manifest

    first = suite.task(f"{1:024x}")
    assert [s.quote for s in first.gold.evidence] == ["Alpha is first.", "It repeats."]
    beta = backend.document(first.gold.evidence[1].doc_id(suite.corpus_id))
    assert beta.text == "The film covers 5 km2. It repeats. It repeats."
    assert first.gold.evidence[1].start == beta.text.rindex("It repeats.")
    assert first.gold.min_calls == 2
    assert first.allowed_tools == ("read_document", "search_corpus")

    second = suite.task(f"{2:024x}")
    assert second.split == "test"
    assert second.gold.evidence[0].source == alpha
    assert [s.quote for s in second.gold.evidence] == [
        "Alpha is first.",
        "A different version of Beta.",
    ]
    assert suite.task(f"{3:024x}").gold.evidence == ()
    assert manifest["unresolved_supporting_facts"] == [
        {"task_id": f"{2:024x}", "title": "Missing", "sent_id": 0, "reason": "missing_title"},
        {"task_id": f"{2:024x}", "title": "Shared", "sent_id": 9, "reason": "missing_sentence"},
        {"task_id": f"{2:024x}", "title": "Empty", "sent_id": 1, "reason": "empty_sentence"},
    ]

    # Rebuilding elsewhere, with reversed input, gives the same suite bytes.
    other = tmp_path / "renamed"
    h.build(list(reversed(fixture_questions())), splits(), other, source=dl.PRIMARY)
    assert load_suite(other / "suite").sha256 == suite.sha256

    report = run_eval(out / "suite", mode="oracle", split="dev", index=out / "index")
    assert report.n_scored == 1 and report.n_completed == 1 and report.n_flagged == 0


def test_sentence_boundaries_are_mapped_per_question(tmp_path: Path) -> None:
    questions = parse(
        [
            record(1, context=[["T", ["One. Two."]]], facts=[["T", 0]]),
            record(
                2, context=[["T", ["One. ", "Two."]], ["T", ["One. ", "Two."]]], facts=[["T", 1]]
            ),
        ]
    )
    out = tmp_path / "out"
    manifest = h.build(questions, {"dev": [questions[0].id], "test": [questions[1].id]}, out)
    suite = load_suite(out / "suite")
    assert len(manifest["documents"]) == 1
    assert manifest["source"] is None
    assert suite.tasks[0].gold.evidence[0].quote == "One. Two."
    assert suite.tasks[1].gold.evidence[0].quote == "Two."


def test_conflicting_titles_and_path_collisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conflict = parse([record(1, context=[["T", ["One."]], ["T", ["Two."]]])])
    with pytest.raises(dl.HotpotError, match="conflicting context"):
        h.build_corpus(conflict)
    monkeypatch.setattr(h, "paragraph_source", lambda title, text: "same.md")
    questions = parse([record(1, context=[["A", ["One."]], ["B", ["Two."]]])])
    with pytest.raises(dl.HotpotError, match="path collision"):
        h.build_corpus(questions)


@pytest.mark.parametrize(
    ("selection", "message"),
    [
        ({"dev": [], "test": [f"{1:024x}"]}, "dev split is empty"),
        ({"dev": [f"{1:024x}"], "test": [f"{1:024x}"]}, "duplicate selected id"),
        ({"dev": [f"{1:024x}"], "test": [f"{9:024x}"]}, "not in the dataset"),
    ],
)
def test_build_refuses_bad_selection(
    tmp_path: Path, selection: dict[h.Split, list[str]], message: str
) -> None:
    out = tmp_path / "out"
    with pytest.raises(dl.HotpotError, match=message):
        h.build(fixture_questions(), selection, out)
    assert not out.exists()


def test_build_refuses_empty_corpus_and_invalid_tasks(tmp_path: Path) -> None:
    out = tmp_path / "out"
    empty = parse([record(1, context=[]), record(2, context=[["E", [""]]])])
    selection: dict[h.Split, list[str]] = {"dev": [empty[0].id], "test": [empty[1].id]}
    with pytest.raises(dl.HotpotError, match="no corpus text"):
        h.build(empty, selection, out)
    invalid = parse([record(1), {**record(2), "answer": ""}])
    with pytest.raises(dl.HotpotError, match="invalid task"):
        h.build(invalid, selection, out)
    assert not out.exists()


def test_build_never_overwrites_and_cleans_failed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep").write_text("keep")
    with pytest.raises(dl.HotpotError, match="already exists"):
        h.build(fixture_questions(), splits(), existing)
    assert (existing / "keep").read_text() == "keep"

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(h, "save_index", fail)
    out = tmp_path / "out"
    with pytest.raises(OSError, match="disk full"):
        h.build(fixture_questions(), splits(), out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["existing"]


@pytest.mark.parametrize("change", ["skip", "missing", "text"])
def test_build_refuses_ingestion_that_changes_the_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    real = ingest_path

    def altered(*args: Any, **kwargs: Any) -> Any:
        from rag_engine.ingestion import SkippedFile

        report = real(*args, **kwargs)
        if change == "skip":
            report.skipped.append(SkippedFile(source="x.md", reason="too large"))
        elif change == "missing":
            report.documents.pop()
        else:
            doc = report.documents[0]
            report.documents[0] = doc.model_copy(update={"text": "changed"})
        return report

    monkeypatch.setattr(h, "ingest_path", altered)
    out = tmp_path / "out"
    with pytest.raises(dl.HotpotError, match=r"skipped|differ"):
        h.build(fixture_questions(), splits(), out)
    assert list(tmp_path.iterdir()) == []


def test_build_refuses_output_created_during_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    real = save_index

    def concurrent(*args: Any, **kwargs: Any) -> None:
        real(*args, **kwargs)
        out.mkdir()

    monkeypatch.setattr(h, "save_index", concurrent)
    with pytest.raises(dl.HotpotError, match="already exists"):
        h.build(fixture_questions(), splits(), out)
    assert list(out.iterdir()) == []
    assert [p.name for p in tmp_path.iterdir()] == ["out"]


# --- CLI ----------------------------------------------------------------------


def test_cli_samples_and_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        record(1),
        record(2, facts=[["Alpha", 5]]),
        record(3),
        record(4),
    ]
    data = json.dumps(rows).encode()
    src = source(data)
    path = tmp_path / "data.json"
    path.write_bytes(data)

    # The CLI verifies against the default pins; use the fixture's pin instead.
    def verified(p: Path) -> tuple[bytes, dl.Source]:
        return dl.read_verified(p, (src,))

    monkeypatch.setattr(h, "read_verified", verified)
    ids = tmp_path / "ids"
    assert (
        h.main(["sample", "--data", str(path), "--dev", "2", "--test", "2", "--out", str(ids)]) == 0
    )
    assert set(h.read_ids(ids)["dev"]) | set(h.read_ids(ids)["test"]) == {r["_id"] for r in rows}
    out = tmp_path / "out"
    assert h.main(["build", "--data", str(path), "--ids", str(ids), "--out", str(out)]) == 0
    captured = capsys.readouterr()
    assert "2 dev, 2 test, 1 documents" in captured.out
    assert "1 supporting fact(s) could not be mapped" in captured.err

    assert h.main(["build", "--data", str(path), "--ids", str(ids), "--out", str(out)]) == 1
    assert "already exists" in capsys.readouterr().err


def test_cli_refuses_unpinned_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "data.json"
    path.write_text(json.dumps([record(1), record(2)]))
    assert h.main(["build", "--data", str(path), "--out", str(tmp_path / "out")]) == 1
    assert "does not match a pinned" in capsys.readouterr().err
    assert h.main(["build", "--data", str(tmp_path / "none"), "--out", str(tmp_path / "o")]) == 1
    assert "error:" in capsys.readouterr().err
