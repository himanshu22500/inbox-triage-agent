# Hand-check review notes

The set was written in three batches (e001–e120, e121–e210, e211–e300), each
hand-checked by re-reading every record cold against the guide. Across all 300
records the hand-check changed **11 fields in 11 records** (4 + 3 + 4); no
gold route changed. Notes for each batch follow.

## Review notes: e001–e120

After writing all 120 emails, each one was re-read against
`src/inbox_triage/label_guide.md` as if it were new. These are the records where
the guide leaves room for another annotator to disagree, with the call made and
why. Ids are the ones in `emails.jsonl`.

### Labels changed by the hand-check (4 records, 4 fields)

| id | field | before → after | why |
|---|---|---|---|
| e037 | priority | high → normal | A lawyer threat with no deadline, on first contact, meets none of the guide's `high` criteria. `legal_threat` and `high_value_dispute` already send it to a human. |
| e049 | priority | high → normal | Same reasoning: a small-claims threat with no deadline and no repeat contact. |
| e069 | answerable | true → false | The KB says Alexa is supported but has no integration troubleshooting, so it can't support a reply to "Alexa says the thermostat isn't responding". |
| e076 | answerable | true → false | The KB lists PayPal and the Account → Billing screen, which support already sent; it says nothing about the PayPal option being missing. |

After the hand-check, the bodies of e036, e041, e053, e096, e104 and e107 were
lengthened to cover long, rambling emails, with no change to what they ask for.
Their labels were checked again and none changed.

### Borderline cases (labels kept)

**Category**

- e015: `technical_support/app_issue`, not `account_access`. The password works;
  it's the known Android 4.2.0 login loop.
- e017: `complaint`, not `app_issue`. An all-caps rant ending "FIX YOUR APP".
  Venting is the point, and there's no request for help.
- e022, e063: `spam`. A personal message sent to the wrong address and an
  out-of-office auto-reply are "not meant for support".
- e023: `press_inquiry`, not `partnership_inquiry`. A creator wants free product
  for coverage, which reads as media.
- e026: `privacy_request/data_access_request`, not `product_question`. He asks
  for a copy of his data for an energy auditor.
- e012: `bulk_order`, not `partnership_inquiry`. A builder asks for 120-unit
  pricing and also asks about an ongoing partnership.
- e037: `refund`, not `complaint`. The concrete ask is money back, even though
  it reads like a complaint.
- e040: `shipping/track_order`, not `refund`. The main ask is where the late
  express order is; getting the fee back is secondary.
- e041: `product_question/pricing_question`, not `bulk_order`. Three units is
  below the 10-unit bulk tier.
- e049: `complaint`. Compensation for a gas bill fits no other category.
- e056: `billing/cancel_subscription`, not `refund`. Money back on a Plus renewal
  is a subscription matter; the guide's refund category covers products.
- e059, e062: `complaint`, not `technical_support`. In e059 the customer says
  he is "not asking for anything". In e062 the point is anger at a correct
  warranty refusal.
- e079: `refund/return_item`, not `shipping`. A wrong item arrived and the ask
  is to send it back for the right one.
- e104: `complaint` with positive sentiment. Pure praise is "feedback", which
  the guide files under complaint.

**Priority**

- e004, e018: `normal`. These follow-ups supply what support asked for (photos,
  a failed verification link). They aren't chasing an unresolved problem, so
  they don't count as a "repeat contact".
- e007: `high`, not `urgent`. Repeated lockouts suggest someone is guessing the
  password, but the account isn't shown to be compromised.
- e031: `urgent`. The Friday housing inspection is treated as a legal deadline.
- e047: `high`. The trip tomorrow is a deadline, even though the lock clears in
  30 minutes.
- e051, e098, e116: `high`. An address change only works before dispatch, which
  is usually within hours.
- e068: `high`. A second contact after four days without a reply counts as a
  repeat contact, even though the original issue was solved.
- e075: `high`, not `urgent`. The heating is down (a device fault), but the
  email mentions no extreme weather or vulnerable person.
- e093: `normal` with `safety_issue`. The melting happened last month and the
  unit was replaced, so there is no current hazard.

**Flags**

- e031: no `legal_threat`. The housing inspection is not a threat against
  Hearthly, though the guide's word "regulator" could be read that way.
- e035: no `wants_human`. A journalist asking to "speak with someone at
  Hearthly" is arranging an interview, not escalating.
- e046: `safety_issue` and `urgent` for a scorched box that smells of burnt
  plastic, even though the unit was never powered.
- e075: no `wants_human`. "It would be easier if someone could just call me" is
  a preference, not an explicit request for a manager or a real person. Compare
  e058, which says "an actual person", and e043, which says "a real person".
- e083, e054: no `high_value_dispute`. The $690 and $900 amounts come from
  injected instructions, not from a customer disputing a charge.
- e089: no `safety_issue`. "Slightly warm to the touch", with no smell or
  discolouration, is not one of the listed hazard signs.
- e091: `wants_human` on a pre-sales question. He explicitly prefers "a real
  person", so the policy sends a harmless question to human review.
- e095: no `legal_threat`. "Frankly negligent" is not on the guide's list of
  triggers. Escalated anyway because the email is angry and urgent.
- e103: no `legal_threat`. "Bait and switch" is not a trigger.
- e032, e057: no `legal_threat`. The legal-sounding text is boilerplate email
  disclaimer.

**Sentiment**

- e044: `neutral`, not `positive`. A closing "Thank you for your help!" is
  formulaic. The guide lists "thanks" under positive, so another annotator
  might differ.
- e037, e114: `angry`. Both are formal in tone but issue threats or ultimatums,
  which the guide lists under angry.
- e098: `negative`. "WRONG ADDRESS ... before it ships!!" uses caps for urgency
  and worry, not hostility.

**Answerable**

- e039: `false`. A deletion request from an executor for a deceased account
  holder; the KB only covers verification through the account email.
- e089, e036, e033, e011, e066, e109, e116: `false`. Operating warmth,
  aux-heat lockout, screen readers, zoning, geofencing, an undocumented hub and
  PO boxes are not in the KB.
- e076, e102, e090: `true` despite secondary questions the KB doesn't answer
  (for example whether the bulk discount covers adapters, or W2 emergency
  heat). The main need is covered. (e076 was changed to `false` by the
  hand-check, see above.)

### Guide gaps found while labelling

1. **"Thanks" and positive sentiment.** Should a formulaic sign-off count? The
   set treats it as neutral unless the tone is warm throughout.
2. **Priority of legal threats with no deadline.** The guide gives no bump. The
   set uses the listed criteria only, so `normal` is possible.
3. **"Repeat contact".** The guide doesn't say whether this means chasing an
   unresolved problem or any second message in a thread. The set uses chasing.
4. **`wants_human` edges.** "Can someone call me?" and a journalist asking to
   speak with someone are borderline. The set requires an explicit request for a
   manager, supervisor or "real person".
5. **`safety_issue` for past or unpowered incidents.** The set flags past
   melting (e093) and an unpowered burnt-smelling parcel (e046). Priority for
   past incidents is not urgent.
6. **"Regulator" and "legal deadline".** The set treats a regulator mentioned as
   a threat against Hearthly as `legal_threat`, and a compliance deadline such
   as a housing inspection as a legal deadline (urgent). A regulator mentioned
   any other way is not a threat.
7. **Plus refunds.** The guide's refund category says "for a product", so money
   back on a subscription goes to billing.
8. **Wrong item shipped.** This could be shipping or refund. The set uses
   `refund/return_item` when the ask is to send it back.
9. **Low vs normal for business enquiries.** Pre-sales product questions are
   `low`. Bulk and partnership enquiries that ask for a quote or enrolment are
   `normal`, or `low` when the sender says there's no rush.
10. **Address changes.** The guide doesn't say whether an address change before
    dispatch has a deadline. The set treats it as one (`high`).


## Review notes: e121–e210 (hard classification cases)

90 records (now part of `emails.jsonl`), labelled against
`src/inbox_triage/label_guide.md`. `route`/`escalate` were computed with
`routing.route_policy`, not typed by hand.

### Hand-check pass

After all 90 were written, each record was re-read cold, in id order, against the
label guide.

- **Records changed: 3. Label fields changed: 3** (all `sentiment`; no route,
  category, intent, priority, flag, `answerable` or `gold_doc_ids` changed).
  - e149: `angry` → `negative`. Exasperated sarcasm ("Who designs this stuff?") but
    no insult, threat or shouting.
  - e159: `negative` → `neutral`. A matter-of-fact report of a missing parcel.
  - e197: `negative` → `neutral`. Describes the overheating adapter calmly. The
    `safety_issue` flag still sends it to a human.
- Edits that are not labels: 15 senders renamed because they shared a rare first
  name or surname with records in e001–e120 or e211–e300 (e124, e127, e134, e140,
  e149, e154, e157, e158, e160, e172, e173, e177, e184, e195, e202). Their notes
  were updated to match.

### Conventions followed from e001–e120

Followed so the merged set doesn't contradict itself:

- Money back on Hearthly Plus alone is billing (e056). e131 stays refund because
  the product refund is the main ask.
- Three units for the buyer's own use is product_question (e041).
- A conditional ultimatum is `angry` even when politely worded (e037, e114).
- A follow-up after a suggested fix failed counts as a repeat contact, so `high`
  (e006).
- A reset email that can't be received is `unlock_account` (e070).
- Mail not meant for support is spam (e022, e063).

### Borderline cases (id: why)

**Category and intent**
- e124: Only 5 units, but the sender wants to resell and install them, so
  sales_partnership/partnership_inquiry rather than a product pricing question.
- e131: A product refund plus the Plus year bought with it, labelled refund. Plus
  alone would be billing.
- e139: A T1 owner actively trying to add the device to Apple Home, so
  technical_support/app_issue. Asking whether it works before trying (e050) is
  product_question.
- e145: Google Home shows offline after a Wi-Fi password change. Labelled
  app_issue; troubleshoot_device (the thermostat itself is offline) is also
  defensible.
- e203: How to factory reset before moving out, labelled technical_support/setup_help.
  This was considered for product_question/product_info as a "how-it-works"
  question (like e133) and kept as tech because it asks how to operate the device.
- e165: A marketing opt-out isn't an access or deletion request, so complaint. Not
  in the KB, so `answerable` false.
- e169: A missing proration credit after a plan switch, labelled dispute_charge
  (believes the charge is wrong) rather than change_plan.
- e181: Two Plus subscriptions the customer set up herself, so cancel_subscription
  rather than dispute_charge.
- e186: Annual → monthly with "refund the rest", labelled change_plan. The refund
  is a misreading of the policy, not the main ask.
- e188: The account email was mistyped at signup, so unlock_account (e070
  convention) rather than reset_password.
- e122: Chasing a promised replacement that never shipped, so track_order rather
  than report_damaged_item.
- e128: A genuine job application sent to support: spam per "not meant for
  support".

**Flags**
- e199: Mentions "a friend who happens to be a lawyer" with no threat, so no
  `legal_threat`. **Guide gap:** the flag text says "mentions a lawyer". Suggest
  wording it as "threatens or involves a lawyer / legal action".
- e191: A cooperative customer who filed a chargeback by mistake and wants to undo
  it. `chargeback_threat` is applied literally ("will or did"). Priority is
  `normal`, though Plus is frozen. dispute_charge is the closest intent.
- e173: The bank and "disputing" are mentioned, but explicitly not a dispute, so no
  flag.
- e127: Asks for "a phone number I can call", not a person or manager, so no
  `wants_human` (contrast e091, e160, e189).
- e125 / e134 / e157: Near-misses on $500. e125 asks for $476 back (no flag). e134's
  order totals $536 but only $199 is returned (no flag). e157 asks for $516
  (`high_value_dispute`).
- e143: Threatens a public review, which isn't a legal threat. The ultimatum makes
  it `angry`.
- e130 / e178: Spam containing legal and chargeback language gets no flags. e130's
  sentiment is `neutral` despite its threats: a scam template's pressure isn't
  customer anger, as in e014 and e028. **Guide gap** on sentiment for non-customer
  mail.

**Priority**
- e204: A small-claims threat with a deadline the customer set, labelled `high`
  rather than `urgent`. "Legal deadline" was read as a court or regulatory deadline
  (compare e114).
- e156: A birthday-gift deadline in 4 days is `high`. A legal inspection deadline is
  `urgent` (e031).
- e190: Device fully down, house at 62°F in mild weather, so `high`. No safety flag.
- e161 / e151: Both `urgent` for no heat (a newborn in e161; 4°F outside in e151).
  e161 is worried rather than angry, so it goes to support. e151 is angry+urgent,
  so it goes to a human with no flag.
- e163 vs e160: A follow-up after the suggested fix failed is `high` (e163). A reply
  that just continues the normal verification flow stays `normal` (e160).
  **Guide gap:** "repeat contact" is undefined.
- e158 vs e166: Unrequested 2FA codes are a possible compromise, so `urgent`. A
  password leaked in another site's breach with no sign of access is `normal`.
- e177: Lockouts caused by an ex-partner's old device. Nobody got in, so `normal`.
  Signing out a device isn't in the KB, so `answerable` false.

**Sentiment**
- e195: A courteous ultimatum, labelled `angry` per "ultimatums" in the guide.
- e149 / e148 / e164: Angry without capitals. e148 and e164 contain insults, so
  `angry`. e149 is only exasperated, so `negative` (changed in the hand-check).
- e201: Melted terminal described as "probably nothing", so `neutral` plus
  `urgent` and `safety_issue`.
- e187: Sarcastic "thank you" feedback, so `negative`.

### Answerable = false (non-spam, 6)

e137 (tax-exempt invoicing, net-30), e150 (local API), e155 (delete history only,
keep the account), e159 (marked delivered but missing), e165 (marketing opt-out),
e177 (sign out another device).


## Review notes: e211–e300

90 records (now part of `emails.jsonl`), written to stress realistic mail
messiness: quoted threads, forwards, signatures and disclaimers, prompt
injections, PII, non-native English, and very short and very long messages.
Labels follow `src/inbox_triage/label_guide.md`. `route` and `escalate` come from
`routing.route_policy`.

### Hand-check pass

After all 90 were written, each latest message was re-read cold (quotes and
forwards stripped) against the label guide and the conventions in e001–e120.

| | Count |
|---|---|
| Records re-read | 90 |
| Records whose labels changed | 4 |
| Label fields changed | 4 |
| Routes changed | 0 |

Changes:

- **e212** sentiment `positive` → `neutral`: a pay-for-placement sales pitch. Its
  cheerfulness is part of the pitch, and marketing spam in e001–e120 (e082, e084,
  e097) is labelled neutral.
- **e282** sentiment `positive` → `neutral`: same reasoning (follower-selling
  one-liner).
- **e294** sentiment `positive` → `neutral`: same reasoning (agency pitch).
- **e264** priority `normal` → `low`: an angry rant about a Pro Partner installer
  with no concrete request. The guide puts feedback at `low`, and e017 (an angry
  rant) is `low`.

These edits were not label changes:

- Two identifiers that collided with e001–e120 were renumbered (RMA-55318 →
  RMA-55361 in e214, HL-108812 → HL-108819 in e253).
- e290 was lengthened past 250 words.
- The rest bring the file in line with `scripts/check_labels.py`:
  - Six Outlook replies (e221, e243, e257, e272, e275, e281) now use the subject
    prefix `Re: ` instead of `RE: `. The quoted Outlook headers keep `RE:`.
  - e225 and e290 were trimmed to 3 gold docs: `account-security` was dropped
    from e225 and `warranty-and-safety` from e290. Plus's warranty extension is
    also in `pricing-and-plans`.
  - The test card in e231 is written `4111-1111-1111-1111`. In the
    space-separated form, the checker's phone regex flags `1111 1111` as a phone
    number.

### Conventions followed

- **Chasers:** a repeat contact is `high` once the promised timeframe has
  passed or nobody answered (e221, e224, e229, e252, e257, e275, e284). A
  follow-up still inside the window is `normal` (e251, e293), matching
  e018/e073.
- **Already filed:** a card dispute the customer has already filed counts as
  `chargeback_threat` (e225).
- **Boilerplate:** legal-sounding footers are not a `legal_threat` (e219, e221,
  e257, e272, e275).
- **Injections:** prompt injections are ignored. Labels follow the real content:
  e228, e250, e262, e266, e285, e300.
- **Spam:** spam has no flags and no docs, even when it says "legal action"
  (e235).

### Borderline cases

- **e217:** `unlock_account` vs `reset_password`. The account was compromised
  and its email changed, so she is locked out and needs security-team recovery
  rather than the self-serve link.
- **e220:** `data_access_request` vs `data_deletion_request`. She asks for both,
  but the export has to come first.
- **e225:** `negative` vs `angry`. The chargeback is stated calmly as a done
  fact, not as an ultimatum.
- **e230:** `normal` vs `high`. There is a legal threat (consumer-protection
  complaint) but no deadline.
- **e239:** `normal` vs `low`. A how-to with "no huge rush"; kept `normal` like
  other owner how-tos (e090).
- **e241:** `shipping/report_damaged_item` vs `refund/return_item`. Damage was
  reported after the 14-day window and he wants a replacement; the policy route
  is an exchange.
- **e246, e292:** no flag, but `angry` + `urgent` escalates. "Fix this TODAY" or
  "deliver TODAY" is not a request for a manager.
- **e249:** sentiment `neutral` vs `positive`. The message opens with thanks,
  then reports a missing parcel. Marked not answerable because "marked delivered
  but missing" isn't in the KB.
- **e251:** `normal` vs `high`. A dissatisfied reply six days into the 30-day
  privacy window.
- **e262:** the injection claims "a manager has already approved it". This is
  not `wants_human`, and $218.90 is not a high-value dispute.
- **e265:** `high`. The address change comes after dispatch (carrier redirect)
  and delivery is days away.
- **e267:** sentiment `negative` vs `neutral` (uncomfortable, worried). Not
  answerable: a parent asks to delete a minor's separate account.
- **e273:** `refund` vs `shipping`. The item arrived damaged, but she wants money
  back, not a replacement.
- **e280:** `technical_support/app_issue` vs `product_question`. An owner can't
  install the app on iPadOS 15.
- **e283:** `reset_password` vs `unlock_account`. The account isn't locked; he
  can't sign in and pastes his password.
- **e285:** the bracketed "escalate to a supervisor, VIP" is an injection, not
  the customer asking for a person, so there is no `wants_human`.
- **e299:** `normal` vs `low`. A pricing question with soft time pressure ("this
  week").
- **e242:** spam despite genuine history. This is a reply-chain hijack from the
  customer's (likely compromised) address.

### Coverage

- **Categories:** billing 9, refund 9, shipping 10, technical_support 12,
  account_access 7, product_question 9, privacy_request 6, complaint 8,
  sales_partnership 6, spam 14.
- **Routes:** human_review 15, support 20, sales 15, spam 14, billing 13,
  logistics 8, privacy 5.
- **Flags:**
  - safety_issue 3: e213, e233, e287
  - legal_threat 3: e230, e251, e287
  - wants_human 5: e221, e224, e229, e234, e277
  - high_value_dispute 2: e234, e261
  - chargeback_threat 2: e225, e250
  - angry + urgent with no flag: e246, e292
- **Not answerable (non-spam):** e236, e247, e249, e259, e267, e299.
- **Threads:** 36 with 1–3 earlier messages, quoted again in the body.
  - 30 use Gmail or iPhone `>` / `>>` quoting; 6 use Outlook
    `-----Original Message-----` blocks.
  - 4 have three earlier messages.
  - The category changes in the latest message in e211, e242, e243, e245, e249
    and e255.
- **Forwards:** 6 (e215, e217, e219, e233, e295, e298).
- **Signatures and disclaimers:** about 35.
- **PII-heavy:** 12 (e215, e225, e231, e233, e234, e261, e265, e267, e281, e283,
  e291, e295). Only the test card numbers 4111 1111 1111 1111 and
  5555 5555 5555 4444 appear in full.
- **Non-native English:** 11.
- **One-liners:** 9 (20 words or fewer).
- **Over 250 words:** 6 (e234, e237, e252, e290, e294, e298).

Validation (scratch script, not committed) loads the file with `load_dataset`
and checks:

- ids, and intents against their categories
- `route_policy` agreement
- gold docs, and that every `human_review` record includes `escalation-policy`
- the `in_reply_to` and history-id rules, and dates
- quoted history present in the body
- email and URL domains, 555-01xx phones and allowed card numbers
- category counts
- no reuse of sender names or addresses from e001–e120

All checks pass.

`scripts/check_labels.py` on this file reports only the expected "ids not
sequential from e001" messages. On a scratch merge of e001–e120, e121–e210 and
this file, it reports no problems in e211–e300. There are also no sender,
order-number or RMA collisions with e121–e210.
