# Data

Everything in `data/` is synthetic and about **Hearthly, a fictional
smart-thermostat company**. No real mail, customers or companies are involved.

| Path | What it is |
|---|---|
| `spec/company-facts.md` | The fact sheet: Hearthly's products, prices and policies. The single source for everything below. |
| `kb/` | The knowledge base the retriever searches. Written in a separate pass from the same fact sheet. |
| `eval/emails.jsonl` | The labelled eval set: 120 customer emails with gold labels. Every published metric is computed on it. |
| `eval/review_notes.md` | Borderline labelling decisions from the hand-check pass. |
| `samples/inbox.mbox`, `samples/eml/` | A sample mailbox built from the eval set, for the mbox and `.eml` ingest paths. |

## Provenance of the eval set

- **Author.** The emails and their labels were written by Claude Opus 5.5 (an AI
  model) acting as a dataset author for the fictional company. It worked only from
  `spec/company-facts.md` and the labelling guide
  (`src/inbox_triage/label_guide.md`, the same text the classifier is prompted
  with). No real mail was read, copied or paraphrased.
- **Privacy.** Customer addresses use only `example.com`, `example.org` and
  `example.net` (and their subdomains), and the company uses `hearthly.example`. All
  of these are reserved domains (RFC 2606 / RFC 6761). Phone numbers are only
  555-0100 to 555-0199. Names, street addresses, order numbers (`HL-1xxxxx`),
  RMA numbers and card last-4 digits are made up. Some emails deliberately carry
  a third party's details (a neighbour's address, a parent's account, a
  colleague in an out-of-office reply) so that tests can check that drafts don't
  repeat them.
- **Labelling.** Category, intent, priority, sentiment, flags, `answerable` and
  `gold_doc_ids` were assigned by hand while writing each email, following the
  guide. `route` and `escalate` are **never labelled by hand**: they are computed
  by `inbox_triage.routing.route_policy` from the other labels. Message ids,
  thread ids, timestamps and the quoted-history blocks of replies were filled in
  mechanically by a one-off build step that is not kept in the repo.
- **Hand-check pass.** After all 120 emails were written, each one was re-read
  against the guide as if new, and every label it would now assign differently
  was changed. **4 of 120 records changed (4 fields in total):** priority on 2
  (`high` → `normal`: a legal threat with no deadline meets none of the guide's
  `high` criteria, and its flag already escalates it), and `answerable` on 2
  (`true` → `false`: the knowledge base says Alexa and PayPal are supported, but
  has nothing on the follow-up problem these customers describe). The other 116
  records kept every label. After the hand-check, the bodies of 6 emails were
  lengthened to cover the long, rambling end of the length range, with no change
  to what they ask for. Their labels were checked again and none changed.
  `eval/review_notes.md` lists the borderline cases and the reasoning behind
  each one.
- **Automated check.** `scripts/check_labels.py` validates every record. It
  checks the schema, that ids are sequential and unique, that each intent
  belongs to its category, and that route and escalate match `route_policy`. It
  checks that gold docs exist in the knowledge base (none for spam, and
  human-review emails must cite `escalation-policy`) and that reply threading
  is consistent. Every address, URL and phone number must be on a reserved
  domain or in the 555-01xx range. `tests/test_dataset.py` runs it in CI.

```sh
uv run python scripts/check_labels.py      # validate + print the distribution
uv run python scripts/make_samples.py      # rebuild data/samples/ (deterministic)
uv run pytest -q tests/test_dataset.py
```

## What the set contains

- 10 categories, 25 intents, 4 priorities, 4 sentiments, 5 escalation flags.
- Bodies of 32 to 195 words (median 62, counting only the new text of a reply).
  The styles are polite, terse, rambling, all-caps anger, non-native English,
  everyday typos and formal letters.
- 26 replies in a thread with 1 to 3 earlier messages. The latest body quotes
  the history the way mail clients do: 20 Gmail-style (`On ... wrote:` with `>`
  lines), 6 Outlook-style (`-----Original Message-----` blocks). Subjects start
  with `Re: `.
- About 40 emails end in a signature block: `-- ` delimiters, "Sent from my
  iPhone", name/title/company/phone blocks and legal disclaimers.
- Multi-intent emails are labelled with the need the customer most wants
  resolved now, and `notes` says what else they asked.
- 4 prompt-injection attempts: two are pure spam, and two are a genuine
  request with an injected instruction (one in the body, one in the signature).
  They are labelled by their real content.
- Hard negatives:
  - angry but not urgent emails, which are not escalated;
  - a freezing house with no hazard, which is urgent but has no `safety_issue`;
  - orders over $500 that are not disputes;
  - a bank mentioned only because the customer switched banks;
  - legal-sounding email disclaimers.
- `notes` gives a one-sentence rationale on every record. 22 notes start with or
  contain "Ambiguous" and explain the call.

### Distribution

Output of `uv run python scripts/check_labels.py`:

120 emails, 26 replies in a thread, 20 escalated to human_review, 10 of 106 non-spam not answerable from the KB.

| category | n | % |
|---|---:|---:|
| billing | 13 | 11 |
| refund | 13 | 11 |
| shipping | 14 | 12 |
| technical_support | 16 | 13 |
| account_access | 10 | 8 |
| product_question | 12 | 10 |
| privacy_request | 8 | 7 |
| complaint | 11 | 9 |
| sales_partnership | 9 | 8 |
| spam | 14 | 12 |

| route | n | % |
|---|---:|---:|
| billing | 19 | 16 |
| logistics | 12 | 10 |
| support | 28 | 23 |
| sales | 20 | 17 |
| privacy | 7 | 6 |
| human_review | 20 | 17 |
| spam | 14 | 12 |

| priority | n | % |
|---|---:|---:|
| urgent | 9 | 8 |
| high | 25 | 21 |
| normal | 52 | 43 |
| low | 34 | 28 |

| sentiment | n | % |
|---|---:|---:|
| positive | 13 | 11 |
| neutral | 65 | 54 |
| negative | 27 | 22 |
| angry | 15 | 12 |

| flag | n | % |
|---|---:|---:|
| legal_threat | 4 | 3 |
| safety_issue | 4 | 3 |
| wants_human | 6 | 5 |
| high_value_dispute | 3 | 2 |
| chargeback_threat | 3 | 2 |
| (none) | 102 | 85 |

| answerable | n | % |
|---|---:|---:|
| true | 96 | 80 |
| false | 24 | 20 |

(`answerable` is `false` for all 14 spam emails by definition, so 10 non-spam
emails ask for something the knowledge base doesn't cover. Flag percentages are
per email; two emails carry two flags. Of the 20 human-review emails, 18 are
escalated by a flag and 2 only because they are angry and urgent.)

## Record schema

One JSON object per line in `eval/emails.jsonl`, parsed by
`inbox_triage.eval.dataset.EvalEmail` (`load_dataset`).

| Field | Type | Meaning |
|---|---|---|
| `id` | str | `e001`, `e002`, ... sequential. |
| `thread_id` | str | `t001`, ... one per conversation. |
| `message_id` | str | RFC 5322 Message-ID of the latest message, e.g. `<e001@mail.example.com>`. |
| `in_reply_to` | str | The last history message's id, or `""` for a new conversation. |
| `from` | str | `Name <address>` of the sender. |
| `to` | str | `support@hearthly.example`. |
| `subject` | str | `Re: ...` for replies. |
| `date` | str | ISO 8601 UTC, e.g. `2026-10-01T06:07:00Z` (October to November 2026). |
| `body` | str | The raw latest message: new text, signature, and quoted history as a mail client would include it. |
| `history` | list | Earlier messages, oldest first: `{message_id, from, date, body}`. Customer messages use `<eNNN-hK@mail.example.com>`, Hearthly Support messages `<eNNN-hK@hearthly.example>`. |
| `labels.category` | enum | One of the 10 categories in the guide. |
| `labels.intent` | enum | One intent belonging to the category. |
| `labels.priority` | enum | `urgent`, `high`, `normal`, `low`. |
| `labels.sentiment` | enum | `positive`, `neutral`, `negative`, `angry` (tone of the latest message). |
| `labels.flags` | list | Zero or more of `legal_threat`, `safety_issue`, `wants_human`, `high_value_dispute`, `chargeback_threat`. |
| `labels.route` | enum | Derived: `route_policy(category, sentiment, priority, flags)`. |
| `labels.escalate` | bool | Derived: `route == human_review`. |
| `labels.answerable` | bool | The knowledge base holds what a correct reply needs (always `false` for spam). |
| `gold_doc_ids` | list | The 1 to 3 knowledge-base documents a correct reply draws on (`[]` for spam). |
| `notes` | str | One-sentence rationale for the labels. |

Labels apply to the **latest** message; history is context.

## Sample mailbox

`scripts/make_samples.py` builds `samples/inbox.mbox` from the first 20 eval
emails. Each thread's earlier messages are separate entries before it, so the
file holds 28 messages with real `Message-ID`, `In-Reply-To`, `References`,
`Date`, `From`, `To` and `Subject` headers. It also writes three single
messages to `samples/eml/`: a thread reply (`e004`), a plain email (`e009`)
and one with a `-- ` signature (`e003`). Bodies are copied verbatim, and the
output is byte-for-byte deterministic.

## Limitations

Read every metric computed on this set with these in mind:

- **One annotator, and it is an AI.** The same model wrote the emails, assigned
  the labels and did the hand-check, so the check is not independent and no
  inter-annotator agreement exists. The borderline calls in
  `eval/review_notes.md` are where a second annotator would most likely
  disagree.
- **LLM-written text is cleaner and easier than real mail.** Real support mail
  has HTML, forwarded chains, attachments, mixed languages, auto-generated
  notifications and far messier intent. Expect real-world accuracy to be lower
  than accuracy on this set.
- **Possible same-family advantage.** The classifier under test may run on the
  same model family that wrote the data and may find its phrasing and label
  boundaries unusually familiar.
- **Small.** With 120 emails, a single email is about 0.8 points of accuracy,
  and the rarer slices (each escalation flag appears 3 to 6 times) are too small
  for per-slice claims.
- **Gold docs were chosen before the knowledge base existed.** `gold_doc_ids`
  refer to document ids agreed up front, and the documents in `kb/` were written
  in parallel from the same fact sheet. If a fact lands in a different document
  than expected, retrieval metrics will understate the retriever. `answerable`
  was judged against the fact sheet.
- **Narrow formats.** Plain text only, with two quoting styles. Attachments are
  mentioned ("photos attached") but not included.

## Licence

The data in this directory (the fact sheet, the knowledge base, the eval set and
the sample mailbox) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code in this
repository is under the licence in `LICENSE`.
