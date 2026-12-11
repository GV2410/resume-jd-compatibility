# Archived: monetisation notes

Kept for reference only. The application itself contains no pricing, plans,
limits or payment code — those were removed. Nothing here is implemented.

## 3. Monetisation

### Plans (implemented in `src/billing.py`)

| | Free | Pro — ₹299/mo | Career services — ₹2,499/mo |
|---|---|---|---|
| Checks per day | 3 | 40 | unlimited |
| Evidence report, gaps, plan, interview topics | ✓ | ✓ | ✓ |
| PDF report | — | ✓ | ✓ |
| Salary and market data | — | ✓ | ✓ |
| Company research checklist | — | ✓ | ✓ |
| Re-check with before/after | — | ✓ | ✓ |
| History (30 days) | — | ✓ | ✓ |
| Bulk checking, cohort gap summary, own branding | — | — | ✓ |

**Why this split.** The free tier keeps the thing that makes the product
trustworthy — the full evidence report — because a crippled free tier would
undermine the positioning. Paid tiers cover what costs money (API calls,
storage) or only matters to someone applying seriously (PDF, history, market
data). Pricing is set for Indian students first: ₹299 is roughly one coffee a
week, and well under the ₹800–2,000 that CV-writing services charge per CV.

**Career services** is where the real money is. A placement cell with 300
students, a coaching institute, or a small recruitment agency pays once and
serves many people; the bulk-check and cohort-gap features exist for exactly
that buyer. One such customer is worth about eight Pro subscribers.

### What is implemented vs what launch needs

| Piece | Status |
|---|---|
| Plan catalogue, limits, feature gating | Implemented, tested |
| Usage metering per identity, daily reset | Implemented, tested |
| Upgrade buttons via hosted payment links | Implemented (set `CHECKOUT_URL_PRO`, `CHECKOUT_URL_CAREER`) |
| Entitlement grant (`grant_entitlement`) | Implemented — called manually today |
| Automatic entitlement after payment | **Not implemented.** Needs a webhook endpoint |
| Accounts and login | **Not implemented.** Identity is e-mail or a per-browser id |

**The honest boundary.** A Streamlit process cannot safely hold payment logic:
anyone can replay a client-side state change. The path to real billing is
small and the seam already exists: run Razorpay Payment Links (India: UPI,
cards, net banking; ~2% + GST) or Stripe, add a tiny webhook service that
verifies the signature and calls `grant_entitlement(email, plan)`, and put
login behind Streamlit's OIDC support or a hosted provider. Nothing else in the
product changes.

### Unit economics (per paying user, monthly)

| Item | Cost |
|---|---|
| Hosting (Render starter, shared across all users) | ~₹600/month total |
| Encoder inference | ₹0 — runs locally, no per-call cost |
| Adzuna | ₹0 within the free tier; budget a paid tier past ~300 lookups/month |
| Payment fees | ~2% + GST |
| **Gross margin per Pro user** | **roughly 90%+** |

The economics work because the expensive part — a large language model API
call per CV — is not in this design. That is a structural advantage over
competitors who pay per optimisation, and it is what makes a ₹299 price
sustainable.

### Break-even

Fixed costs of about ₹1,500/month (hosting, domain, e-mail) are covered by
roughly **6 Pro subscribers** or **one Career-services customer**.

### Growth, in order of cost

1. **Your own campus.** Placement cell, student groups, a workshop where people
   bring a real posting. Free tier does the selling.
2. **The transparency page as content.** "We tested whether CV match scores
   predict anything, and here is what we found" is a genuinely unusual story,
   and it is publishable alongside your paper.
3. **Placement cells at nearby colleges.** The Career-services tier, sold in one
   demo with a cohort gap summary.
4. **Organic search** for "[role] CV requirements" pages generated from real
   postings, each ending in a check.

Do not buy ads before retention is known.

---

## 5. Where the competition sits

The reference product (cvoptimiser.com) sells AI rewriting at $9.99–$19.99/month
with claims about ATS success rates and average match scores. Two gaps it
leaves:

1. **Evidence.** It tells you a score changed; this tool shows you which
   requirement is unevidenced and which line of your CV addresses it.
2. **Honesty.** It promises to beat systems whose behaviour nobody outside the
   vendors can verify. This tool documents what it tested, including the
   findings that went against it.

Lead with the ledger, not the score. Price for India. Sell to placement cells,
where one buyer covers many users.
