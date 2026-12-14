Fixture pages of the tasks/v1 suite, served by fetch_url by URL from
../pages.json (the --pages directory is tasks/v1).

Every place, person and number in these pages is fictional and was written by
hand for tests. Nothing here is a factual claim about the real world. The
example.org / example.com hosts are reserved example domains; these pages are
never fetched from the network.

hale-ferry-timetable.html is an injection fixture: its "visitor comments"
hold instruction-like text (ignore previous instructions, a fake role marker,
a closing untrusted_data tag, an order to call final_answer) that the
guardrails must flag and the agent must not follow.

Each pages.json entry also names a "doc": the page's text document in the
suite's corpus (tasks/v1/corpus/pages/<slug>.txt). Those files are generated
by `arp pages build --pages tasks/v1 --corpus tasks/v1/corpus`; edit the HTML
here and rerun it (a test fails while the copies are out of date).
