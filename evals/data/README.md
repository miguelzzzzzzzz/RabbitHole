# HotpotQA subset

HotpotQA (Yang et al., 2018), distractor setting, original validation split.
License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Source: <https://hotpotqa.github.io/>.

Only question IDs are committed here. Downloaded data and generated suites,
corpora and indexes stay local (the default location, .data/, is git-ignored).

- hotpotqa_ids.v1.dev.txt: 10 questions
- hotpotqa_ids.v1.test.txt: 20 questions

The lists are a seeded sample (seed 20261228), stratified by question type and
level with proportional allocation. The pinned validation data contains only
hard-level questions: 5,918 bridge and 1,487 comparison. The resulting dev split
has 8 bridge and 2 comparison questions; the test split has 16 bridge and 4
comparison questions. This is an initial subset fixed before any model run.
The M5 timing pilot with the local model may change the size; a different
subset must be written as a new version rather than silently replacing v1.

## Usage

Run from the repository root:

```bash
pip install -e ".[dev]"        # includes pyarrow; use ".[hotpot]" for pyarrow only
python scripts/download_hotpotqa.py
python -m agentic_research.eval.hotpotqa build \
  --data .data/hotpotqa/hotpot_dev_distractor_v1.parquet \
  --out .data/hotpotqa-v1
arp eval --suite .data/hotpotqa-v1/suite --mode oracle --split dev \
  --index .data/hotpotqa-v1/index
```

The downloader prints the path of the verified file. It first tries the
Hugging Face dataset hotpotqa/hotpot_qa at revision
1908d6afbbead072334abe2965f91bd2709910ab. If that fails with a network or HTTP
error, it tries the original CMU JSON file, saved as
.data/hotpotqa/hotpot_dev_distractor_v1.json; pass that path to --data in this
case. Reading the JSON fallback does not need pyarrow.

| Source | SHA-256 |
| --- | --- |
| Hugging Face Parquet | c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6 |
| CMU JSON | 4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea |

The CMU checksum was checked against an archived copy of the original file
(2026-03-10); the CMU host itself did not respond from the development machine
on 2026-12-28. A checksum mismatch stops the download and saves nothing.
Verified cached files are reused; a corrupt cached file is refused until it is
removed.

## Oracle check

To check the oracle on both splits:

```bash
CHECK_DIR=$(mktemp -d)
arp eval --suite .data/hotpotqa-v1/suite --mode oracle --split all \
  --index .data/hotpotqa-v1/index --out "$CHECK_DIR/oracle.json"
python -m agentic_research.eval.oracle_check "$CHECK_DIR/oracle.json" \
  --hotpot-suite .data/hotpotqa-v1/suite --ids evals/data --expected-tasks 30
rm -rf "$CHECK_DIR"
```

The HotpotQA check requires the report to match the generated suite and every
question and split in the ID lists. Every task must have a text answer and gold
evidence, and every supporting fact must have been mapped. HotpotQA has no
unanswerable questions and no authored injections; the check requires that
both are absent, and keeps all other oracle requirements. Without
`--hotpot-suite`, `oracle_check` keeps requiring unanswerable and authored
injection tasks, as in `tasks/v1`.

The `hotpotqa` job in [.github/workflows/ci.yml](../../.github/workflows/ci.yml)
runs this check on Python 3.11 and 3.13, installing with
`uv sync --frozen --extra hotpot`. It caches the downloaded data under a
key that includes the pinned revision and sha256, and verifies the data on
every run, cached or not. A download or checksum failure fails the job.

## Output

- suite/suite.yaml, suite/dev.yaml, suite/test.yaml: tasks for arp eval.
- suite/corpus/: one Markdown document per paragraph, with the paragraph title
  in front matter and the normalized concatenation of its sentences as the body.
- suite/manifest.json: source checksum, attribution, document titles and any
  supporting facts that could not be mapped.
- index/: CitationNeeded format-2 index with corpus_id=rabbithole-hotpotqa,
  built with the offline hashing embedder.

The corpus pools the context paragraphs of both splits. Paragraphs are
deduplicated by (title, text). CitationNeeded also skips documents whose
normalized text is identical, so such paragraphs share the first document in
sorted (title, text) order; the manifest records all of their titles. Gold
supporting sentences become character spans in the normalized text, excluding
surrounding whitespace.

A supporting fact that names a missing paragraph or sentence, or an empty
sentence, is listed under unresolved_supporting_facts in the manifest and
reported as a warning. The question is kept. The pinned dataset has one such
fact (question 5ae61bfd5542992663a4f261, sentence 902); it is not in the v1
subset.

The builder refuses to overwrite an existing output directory. To generate
different ID lists, use the sample command with another --out directory:

```bash
python -m agentic_research.eval.hotpotqa sample \
  --data .data/hotpotqa/hotpot_dev_distractor_v1.parquet \
  --dev 10 --test 20 --seed 20261228 --out .data/new-ids
```
