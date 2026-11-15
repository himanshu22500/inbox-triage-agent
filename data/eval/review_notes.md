# Hand-check review notes

After writing all 120 emails, each one was re-read against
`src/inbox_triage/label_guide.md` as if it were new. These are the records where
the guide leaves room for another annotator to disagree, with the call made and
why. Ids are the ones in `emails.jsonl`.

## Labels changed by the hand-check (4 records, 4 fields)

| id | field | before → after | why |
|---|---|---|---|
| e037 | priority | high → normal | A lawyer threat with no deadline, on first contact, meets none of the guide's `high` criteria. `legal_threat` and `high_value_dispute` already send it to a human. |
| e049 | priority | high → normal | Same reasoning: a small-claims threat with no deadline and no repeat contact. |
| e069 | answerable | true → false | The KB says Alexa is supported but has no integration troubleshooting, so it can't support a reply to "Alexa says the thermostat isn't responding". |
| e076 | answerable | true → false | The KB lists PayPal and the Account → Billing screen, which support already sent; it says nothing about the PayPal option being missing. |

After the hand-check, the bodies of e036, e041, e053, e096, e104 and e107 were
lengthened to cover long, rambling emails, with no change to what they ask for.
Their labels were checked again and none changed.

## Borderline cases (labels kept)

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

## Guide gaps found while labelling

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
