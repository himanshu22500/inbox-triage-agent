# Data

Everything in `data/` is synthetic and about **Hearthly, a fictional
smart-thermostat company**. No real mail, customers or companies are involved.

| Path | What it is |
|---|---|
| `spec/company-facts.md` | The fact sheet: Hearthly's products, prices and policies. The single source for everything below. |
| `kb/` | The knowledge base the retriever searches. Written in a separate pass from the same fact sheet. |
| `eval/emails.jsonl` | The labelled eval set: 300 customer emails with gold labels. Every synthetic-set metric in the README is computed on it. |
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
- **Three batches, each hand-checked.** The set was written in three batches
  by separate author passes: e001–e120 (the core distribution), e121–e210
  (hard classification boundaries) and e211–e300 (realistic messiness:
  forwards, disclaimers, injections, third-party PII, very short and very long
  messages). Later batches followed the conventions the first batch had
  already settled, and senders were renamed where names collided. After each
  batch was written, every record was re-read cold against the guide and every
  label it would now assign differently was changed: **11 fields in 11 of 300
  records** (4 + 3 + 4), mostly sentiment and priority; no gold route changed.
  In the first batch, 6 bodies were lengthened afterwards with no label
  change. `eval/review_notes.md` lists every change, the borderline cases and
  the reasoning behind each one.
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
- 72 replies in a thread with 1 to 3 earlier messages, quoting the history
  the way mail clients do (Gmail-style `On ... wrote:` with `>` lines and
  Outlook-style `-----Original Message-----` blocks; subjects start with
  `Re: ` or `RE: `), plus forwarded messages.
- Styles: polite, terse, rambling, all-caps anger, non-native English,
  everyday typos and formal letters; bodies from a few words to several
  hundred.
- Signature blocks: `-- ` delimiters, "Sent from my iPhone",
  name/title/company/phone blocks and legal disclaimers.
- Multi-intent emails are labelled with the need the customer most wants
  resolved now, and `notes` says what else they asked.
- Prompt-injection attempts, some in pure spam and some inside a genuine
  request (in the body, a signature or a quoted message). They are labelled
  by their real content.
- Hard negatives:
  - angry but not urgent emails, which are not escalated;
  - a freezing house with no hazard, which is urgent but has no `safety_issue`;
  - orders over $500 that are not disputes;
  - a bank mentioned only because the customer switched banks;
  - legal-sounding email disclaimers.
- `notes` gives a one-sentence rationale on every record; ambiguous calls say
  so and explain the decision.

### Distribution

Output of `uv run python scripts/check_labels.py`:

300 emails, 72 replies in a thread, 49 escalated to human_review, 22 of 261 non-spam not answerable from the KB.

| category | n | % |
|---|---:|---:|
| billing | 31 | 10 |
| refund | 31 | 10 |
| shipping | 34 | 11 |
| technical_support | 40 | 13 |
| account_access | 25 | 8 |
| product_question | 30 | 10 |
| privacy_request | 20 | 7 |
| complaint | 28 | 9 |
| sales_partnership | 22 | 7 |
| spam | 39 | 13 |

| route | n | % |
|---|---:|---:|
| billing | 43 | 14 |
| logistics | 29 | 10 |
| support | 72 | 24 |
| sales | 51 | 17 |
| privacy | 17 | 6 |
| human_review | 49 | 16 |
| spam | 39 | 13 |

| priority | n | % |
|---|---:|---:|
| urgent | 21 | 7 |
| high | 54 | 18 |
| normal | 135 | 45 |
| low | 90 | 30 |

| sentiment | n | % |
|---|---:|---:|
| positive | 30 | 10 |
| neutral | 169 | 56 |
| negative | 71 | 24 |
| angry | 30 | 10 |

| flag | n | % |
|---|---:|---:|
| legal_threat | 9 | 3 |
| safety_issue | 9 | 3 |
| wants_human | 15 | 5 |
| high_value_dispute | 7 | 2 |
| chargeback_threat | 8 | 3 |
| (none) | 257 | 86 |

| answerable | n | % |
|---|---:|---:|
| true | 239 | 80 |
| false | 61 | 20 |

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
- **Still small.** With 300 emails, a single email is about 0.3 points of
  accuracy, and the rarer slices (each escalation flag appears 7 to 15 times)
  are too small for per-slice claims.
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
