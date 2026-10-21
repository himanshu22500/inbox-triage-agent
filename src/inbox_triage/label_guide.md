# Labelling guide

The single specification for triage labels. The eval set's annotators and the
classifier's prompt both use this text, so a disagreement is a model error or a
guide gap, never two different specs. Label the **latest message** of a thread;
earlier messages are context.

## Category (exactly one: the customer's primary need)

When an email mixes needs, pick the one the customer most wants resolved now.
A complaint that ends in a concrete request ("refund me") takes the request's
category; use `complaint` only when venting or feedback *is* the point.

| Category | Use for |
|---|---|
| `billing` | Subscription charges, invoices, duplicate or unexpected charges, payment methods, cancelling or changing a Hearthly Plus plan. |
| `refund` | Getting money back for a product or returning a product. |
| `shipping` | Order status, tracking, late/lost/damaged deliveries, changing a delivery address. |
| `technical_support` | The device or app misbehaves, error codes, setup and installation help, integrations. |
| `account_access` | Can't log in, password reset, locked account, two-factor problems. |
| `product_question` | Pre-sales or how-it-works questions: features, compatibility, prices, plan differences. |
| `privacy_request` | Asking for a copy of their data, or for their data/account to be deleted (GDPR/CCPA). |
| `complaint` | Dissatisfaction or feedback where no concrete request in another category is the point. |
| `sales_partnership` | Bulk/business orders, reseller or installer partnerships, press and media. |
| `spam` | Unsolicited marketing, phishing, scams, messages not meant for support. |

## Intent (exactly one; must belong to the category)

- billing: `dispute_charge`, `update_payment_method`, `cancel_subscription`, `change_plan`
- refund: `request_refund`, `return_item`
- shipping: `track_order`, `report_lost_package`, `report_damaged_item`, `change_address`
- technical_support: `troubleshoot_device`, `setup_help`, `app_issue`
- account_access: `reset_password`, `unlock_account` (locked out, 2FA lost)
- product_question: `product_info`, `compatibility_question`, `pricing_question`
- privacy_request: `data_access_request`, `data_deletion_request`
- complaint: `complaint`
- sales_partnership: `bulk_order`, `partnership_inquiry`, `press_inquiry`
- spam: `spam`

`request_refund` = wants money back; `return_item` = wants to send it back or
exchange it (a refund may follow). `dispute_charge` = a charge they believe is
wrong (duplicate, unrecognised, after cancelling).

## Priority

- `urgent`: a possible safety hazard (overheating, burning smell, sparks, smoke);
  no heating or cooling in extreme weather or with a vulnerable person at home;
  a compromised account; a legal deadline.
- `high`: money taken in error, a device or service fully down, a deadline in
  the next few days, or a repeat contact about an unresolved problem.
- `normal`: an ordinary request that needs an answer.
- `low`: general questions with no time pressure, feedback, spam.

## Sentiment (the customer's tone in the latest message)

- `positive`: thanks, praise, friendly enthusiasm.
- `neutral`: matter-of-fact.
- `negative`: disappointed, frustrated, worried.
- `angry`: hostile, insulting, all-caps shouting, threats, ultimatums.

## Flags (zero or more; each one sends the email to a human)

- `legal_threat`: mentions a lawyer, lawsuit, suing, small claims court, a
  regulator or consumer-protection complaint, or "legal action".
- `safety_issue`: the device may be dangerous: overheating, burning smell,
  melting, sparks, smoke, fire, electric shock. (Not "the house is cold".)
- `wants_human`: explicitly asks for a manager, supervisor, or a real person.
- `high_value_dispute`: disputes or asks back an amount **over $500**.
- `chargeback_threat`: says they will (or did) dispute the charge with their bank
  or card issuer, or file a chargeback.

## Route (derived, never labelled by hand)

`routing.route_policy(category, sentiment, priority, flags)`: spam → `spam`; any
flag, or `angry` + `urgent` → `human_review`; otherwise by category (billing and
refund → `billing`, shipping → `logistics`, technical_support, account_access and
complaint → `support`, product_question and sales_partnership → `sales`,
privacy_request → `privacy`).
