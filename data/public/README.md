# Public evaluation set: Bitext customer-support sample

`bitext_sample.jsonl` holds customer messages from the public **Bitext customer
support dataset**, mapped onto our labels and written as `EvalEmail` records
(`src/inbox_triage/eval/dataset.py`). It is a second, independent test of the
**classifier and router**, next to the synthetic Hearthly set: different
authors, different phrasing (typos, slang, keyword-only messages), and labels we
did not write.

> **Licence: the data files in this directory are under the Community Data
> License Agreement – Sharing 1.0 (CDLA-Sharing-1.0), not the repository's MIT
> licence.** See [Licence and attribution](#licence-and-attribution).

**Records:** 300

## What is gold on this set

Only **category**, **intent** and **route** (with `escalate`) are evaluated
here. The source labels intents only; the other label fields are filled by a
fixed rule so that every record is a valid `EvalEmail`, and they must **not** be
scored.

| Field | Gold? | Where it comes from |
|---|---|---|
| `labels.category`, `labels.intent` | yes | the source intent, through the mapping table below |
| `labels.route`, `labels.escalate` | yes | `routing.route_policy(category, sentiment, priority, flags)` |
| `labels.priority` | **no** | always `normal` |
| `labels.sentiment` | **no** | `negative` when Bitext tags the message `W` (offensive language), else `neutral` |
| `labels.flags` | **no** | always `[]`; rows that would raise a flag are excluded (see Sampling) |
| `labels.answerable`, `gold_doc_ids` | **no** | `false` / `[]`: the knowledge base is not written for these messages, so retrieval and drafting are not scored here |

Route is still gold because no record has a flag or an `urgent` priority, so
`route_policy` returns the category's team queue whatever the non-gold fields
say: billing for refund, logistics for shipping, support for account access and
complaints.

## Source

| | |
|---|---|
| Dataset | Bitext – Customer Service Tagged Training Dataset for LLM-based Virtual Assistants |
| Publisher | Bitext Innovations ("(c) Bitext Innovations, 2024") |
| Page | <https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset> |
| File | `Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv` |
| Revision (commit) | `430d1a89bd93bd1fa23c16f29dd53e73f0087443` |
| Download URL | <https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv> |
| Size | 19,202,474 bytes |
| SHA-256 | `6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434` |
| Licence | CDLA-Sharing-1.0 (dataset card metadata `license: cdla-sharing-1.0`) |
| Fetched | 2026-12-06 |

The file has 26,872 rows and the columns `flags, instruction, category, intent,
response`: 27 intents in 11 source categories (the card says 10; the file also
has `CONTACT`). We use `instruction` (the customer message), `intent` and
`flags` (Bitext's language-variation tags); `response` is not used. The card
describes the data as hybrid synthetic: generated with NLP/NLG from natural seed
texts and curated by linguists. It contains no real customer messages, and its
entity slots are placeholders such as `{{Order Number}}`.

Why this dataset: it is public, ungated, labelled by intent, licensed for
redistribution of a derived subset, contains no personal data, and is customer
support in the e-commerce sense our labels describe. Alternatives considered
(2026-12-06): the multilingual email-style ticket set
`Tobi-Bueck/customer-support-tickets` is CC-BY-NC-4.0 (non-commercial); ABCD
(`asappresearch/abcd`, MIT) is multi-turn agent chat with role-played customer
personas and workflow labels, so its first customer turn is often just a
greeting; "Customer Support on Twitter" is real people's tweets without intent
labels; and smaller synthetic sets on Hugging Face have little documented
provenance.

## Licence and attribution

CDLA-Sharing-1.0, official text: <https://cdla.dev/sharing-1-0/>. An unmodified
copy is in [`LICENSE-CDLA-Sharing-1.0.txt`](LICENSE-CDLA-Sharing-1.0.txt) (the
SPDX copy, checked word for word against the official page on 2026-12-06).

The licence lets anyone use and republish the data, including commercially. Its
conditions when you publish data received under it (Section 3), and how this
directory meets them:

| Obligation | How it is met |
|---|---|
| 3.1(a), 3.3: publish the data, including your changed version ("Enhanced Data"), under the same, unmodified agreement, and include its text, name or a link | `bitext_sample.jsonl` is released under CDLA-Sharing-1.0; the full text sits next to it, and this README names and links it |
| 3.1(b): files containing changed data carry prominent notices that they were changed | this README's [Changes from the source](#changes-from-the-source), and every record's `notes` field says `changed from the source` |
| 3.1(c): keep the credit to the data provider (notices, provider name, links) | the dataset name, "(c) Bitext Innovations, 2024", and links to the dataset page and pinned file above |
| 3.2, 3.3: add no further restrictions | none are added; anyone may republish this sample under CDLA-Sharing-1.0 |

The licence places no obligations on **Results** (Section 3.5), so metrics and
reports computed on this set are not covered by it. The fetch script and tests
are code, under the repository's MIT licence. If you copy `bitext_sample.jsonl`
elsewhere, take this README (or at least the attribution) and the licence text
with it.

## Changes from the source

- Kept 6 of 27 intents (mapping below), dropped duplicate messages and rows that
  state an amount over $500, and took a seeded sample of 300.
- Replaced Bitext placeholders with fixed fictional values (table below). All
  other text, including typos, slang and offensive words, is unchanged apart from
  trimming leading and trailing whitespace.
- Wrapped each message in email fields: `id` `p001…`, `thread_id` `tp001…`,
  `message_id` `<p001.bitext@example.com>`, sender `Customer 001
  <customer001@example.com>`, `to` `support@company.example`, a subject, a date,
  and `history: []`.
- Added our labels (category, intent, route) and the non-gold defaults above.
- `notes` records the original intent: `public:bitext intent=<source intent>; …`.

Placeholder values depend only on the record number `n` (1-based), so the output
is reproducible:

| Placeholder | Value |
|---|---|
| `{{Order Number}}` | `ORD-` + (100000 + n), e.g. `ORD-100005` |
| `{{Invoice Number}}` | `INV-` + (200000 + n) |
| `{{Refund Amount}}` | one of 25, 39.99, 49, 59.99, 75, 89.50, 120, 149, 199, 249 (all under $500) |
| `{{Currency Symbol}}` | `$` |
| `{{Account Type}}`, `{{Account Category}}` | Standard, Premium or Pro |
| `{{Person Name}}` | Jane Doe, John Roe or Joe Bloggs (stock placeholder names) |
| `{{Delivery City}}` | Springfield, Riverton or Lakeside |
| `{{Delivery Country}}` | Canada, Mexico or Ireland |

Subjects rotate through six label-neutral phrases ("Support request",
"Question", "Need some help", "Customer inquiry", "Help please", "Quick
question"). A subject derived from the intent would hand the classifier the
answer. Dates start at 2026-01-05 09:00 UTC and advance one hour per record.

## Label mapping

A source intent is kept only when its messages fit exactly one of our
category/intent pairs (`src/inbox_triage/label_guide.md`).

**Kept (6 source intents → 4 categories, 5 intents):**

| Source category | Source intent | Our category | Our intent | Route | Note |
|---|---|---|---|---|---|
| ACCOUNT | `recover_password` | `account_access` | `reset_password` | support | passwords, PINs, access keys |
| ORDER | `track_order` | `shipping` | `track_order` | logistics | status / ETA of a numbered order |
| SHIPPING | `change_shipping_address` | `shipping` | `change_address` | logistics | edit or correct a delivery address |
| REFUND | `get_refund` | `refund` | `request_refund` | billing | wants money back |
| REFUND | `track_refund` | `refund` | `request_refund` | billing | asks after a refund already due; our taxonomy has no refund-status intent, and the customer still wants money back |
| FEEDBACK | `complaint` | `complaint` | `complaint` | support | wants to file a complaint or claim with the company; names no lawyer, court or regulator, so no `legal_threat` |

**Dropped (21 source intents):**

| Source category | Source intent | Why it is dropped |
|---|---|---|
| ORDER | `cancel_order` | no order-cancellation intent; not a subscription cancellation |
| ORDER | `change_order` | no order-modification intent |
| ORDER | `place_order` | buying a few items is neither a product question nor a bulk order |
| DELIVERY | `delivery_period` | mixes the ETA of an existing order (`track_order`) with generic delivery-time questions (`product_info`) |
| DELIVERY | `delivery_options` | pre-sales delivery questions sit between `shipping` and `product_question` |
| SHIPPING | `set_up_shipping_address` | adds an address to the profile; also reports form errors (`shipping` vs `technical_support`) |
| REFUND | `check_refund_policy` | a policy question sits between `refund` and `product_question` |
| INVOICE | `check_invoice` | billing, but no invoice intent in our taxonomy |
| INVOICE | `get_invoice` | billing, but no invoice intent in our taxonomy |
| PAYMENT | `check_payment_methods` | accepted-payment questions sit between `billing` and `product_question` |
| PAYMENT | `payment_issue` | a failed payment vs a wrong charge (`update_payment_method` vs `dispute_charge`) is unknown |
| CANCEL | `check_cancellation_fee` | a fee question sits between `billing`/`cancel_subscription` and `product_question`/`pricing_question` |
| ACCOUNT | `create_account` | no sign-up intent |
| ACCOUNT | `edit_account` | no profile-edit intent |
| ACCOUNT | `delete_account` | mixes cancelling a plan tier (`billing`/`cancel_subscription`) with deleting the account (`privacy_request`/`data_deletion_request`) |
| ACCOUNT | `switch_account` | mixes moving to another plan tier (`billing`/`change_plan`) with switching between profiles |
| ACCOUNT | `registration_problems` | a sign-up error sits between `account_access` and `technical_support`/`app_issue` |
| CONTACT | `contact_customer_service` | asks for a channel, not about a problem; no matching intent |
| CONTACT | `contact_human_agent` | wanting a person is our `wants_human` flag, not a category; no underlying request |
| FEEDBACK | `review` | asks how to leave a review: `complaint` (feedback) vs `product_question` |
| SUBSCRIPTION | `newsletter_subscription` | no newsletter intent; not a paid subscription |

## Sampling

`scripts/fetch_public_dataset.py --n 300 --seed 13` (the defaults):

1. Download the pinned file over HTTPS and check its SHA-256; stop on a mismatch.
2. Read it row by row and keep rows of the 6 kept intents.
3. Drop rows that state an amount over $500 (`$1499`, `1200 dollars`): our guide
   would raise `high_value_dispute` there, a flag the source does not label
   (4 rows).
4. De-duplicate messages within each intent (case and whitespace folded) and
   sort each pool.
5. Stratify: 300 split evenly over our 4 categories (75 each), then evenly over
   the source intents inside a category (38 + 37 for shipping and refund),
   remainders to the first in alphabetical order.
6. `rng = random.Random(13)`; for each category and source intent in
   alphabetical order, `rng.sample(pool, k)`; then `rng.shuffle` the whole list
   and number it `p001…p300`.

Pool sizes after steps 2–4: `change_shipping_address` 961, `complaint` 997,
`get_refund` 910, `recover_password` 988, `track_order` 783, `track_refund` 689.
The same file, `--n` and `--seed` always give a byte-identical JSONL.

## Counts

### By category

| Category | Records |
|---|---|
| `account_access` | 75 |
| `complaint` | 75 |
| `refund` | 75 |
| `shipping` | 75 |

Routes: support 150, billing 75, logistics 75; none escalated.

### By source intent

| Source intent | Records |
|---|---|
| `change_shipping_address` | 38 |
| `complaint` | 75 |
| `get_refund` | 38 |
| `recover_password` | 75 |
| `track_order` | 37 |
| `track_refund` | 37 |

## Limitations

- **Chat-style utterances, not email threads.** Messages are short (2–14 words,
  median 9), single-turn, with no greeting, signature, quoted history or
  attachments. Thread reconstruction and quote stripping are not exercised.
- **Coverage.** 4 of our 10 categories and 5 of 25 intents. The classifier
  still chooses among all labels, so the set measures confusion into other
  categories, but it says nothing about recall on billing, technical support,
  product questions, privacy, sales or spam. No record should escalate, so it
  cannot measure escalation recall.
- **Placeholder text.** Order numbers, amounts and names are filled from small
  fixed lists; real mail has more varied entities.
- **Generated, American English.** The source is generated from seed texts
  (hybrid synthetic), in American English and an American retail register. About
  6% of messages are deliberately offensive variants (Bitext tag `W`).
- **Label noise from the source.** Bitext's intents are machine-assisted; some
  messages fit their intent loosely (e.g. "someone stole my account PIN" under
  `recover_password` is also a compromised account, `urgent` under our guide).
  Our mapping adds its own judgement, documented above.
- **Not scored here:** priority, sentiment, flags, retrieval, drafting and the
  critic.

## Reproduce

```bash
uv run python scripts/fetch_public_dataset.py          # downloads ~19 MB to a temp dir, then deletes it
uv run python scripts/fetch_public_dataset.py --csv /path/to/local/copy.csv   # checked by SHA-256
uv run pytest -q tests/test_public_dataset.py          # offline checks of this directory
```
