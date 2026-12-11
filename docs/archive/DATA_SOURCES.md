# Data sources and integrations

Which company-review and salary data this application can legally use, what it
uses instead, and the compliance points that follow. Researched September 2026;
re-check before any public deployment, because these terms change.

---

## 1. Glassdoor and AmbitionBox: the direct answer

**Neither offers a free developer API you can build on.**

| | Glassdoor | AmbitionBox |
|---|---|---|
| Public API | Retired in 2022 | Never published one |
| Current access | Enterprise partnership, reviewed per applicant, no rate card | None |
| Free tier | No | No |
| Self-serve key | No | No |
| What the old API returned | Employer profiles, ratings and salary *aggregates* — never per-review text, interview reports or live salary submissions | — |

Glassdoor's remaining "API" help page describes Glassdoor Customer Insights, a
B2B subscription for employer-brand teams, not a developer product. Glassdoor
merged into Indeed (Recruit Holdings) in July 2026, which makes a self-serve
developer programme less likely, not more.

### The scraper option, and why this project rejects it

Marketplaces (Apify, RapidAPI, others) sell "Glassdoor APIs" and "AmbitionBox
APIs". They are scrapers: they fetch the public pages through residential proxy
pools to get past bot protection, and charge per result. Using them in a paid
product means:

1. **Terms-of-service breach.** Both sites prohibit automated collection.
   AmbitionBox belongs to Info Edge (Naukri), which actively enforces against
   scraping of its properties in India.
2. **Copyright.** Review text is authored content. Aggregate ratings are facts;
   the paragraphs people write are not. Republishing them is the risky part.
3. **Operational fragility.** Both sites re-skin regularly; a scraper breaks
   without warning, in the middle of a paid feature.
4. **Cost per result** that scales with usage, on a feature you would be giving
   to free users.
5. **Reputational risk** for a product whose entire positioning is honesty.

The public-scraping case people cite (hiQ v. LinkedIn, US) concerned the
Computer Fraud and Abuse Act, not contract or copyright, and does not make
contract breach or republication safe — least of all under Indian law.

**Decision:** the product **links out** to AmbitionBox, Glassdoor, Levels.fyi,
LinkedIn, the company's careers page and news, with a research checklist the
user fills in themselves (`src/market_data.research_links`, Market tab). Deep
linking is normal web behaviour and sends those sites traffic. The user sees each
review in context, with its date and the reviewer's role — which is better
research practice anyway.

---

## 2. What the application uses instead

### Implemented: Adzuna (salary and vacancies)

| | |
|---|---|
| Access | Self-serve `app_id` + `app_key` from developer.adzuna.com |
| Free tier | Roughly 1,000 calls/month |
| Coverage | 16+ countries including India |
| Used endpoints | `histogram` (salary distribution), `top_companies`, `search` (live postings) |
| Implementation | `src/market_data.py`, 24-hour disk cache, stale-cache-on-failure, three calls per lookup |
| Caveat shown to users | Advertised salaries, some of them Adzuna's own estimates — not what people are paid |

Check Adzuna's terms for commercial use and attribution before launch; the app
already displays source and retrieval time on every figure.

### Worth adding next

| Source | Gives you | Access | Fit |
|---|---|---|---|
| **O\*NET Web Services** | Occupation tasks, skills, typical preparation | Free, registration | Interview prep and skill taxonomy enrichment; US-centric |
| **ESCO** (EU) | Multilingual skills/occupations taxonomy | Free download | Replaces the hand-curated seed taxonomy |
| **US BLS** | Official wage statistics by occupation and area | Free key | Trustworthy US salary anchor |
| **data.gov.in / NCS** | Indian labour statistics | Free, patchy | Weak for role-level pay; use with care |
| **JSearch, Coresignal, Bright Data** | Aggregated postings/company data | Paid | Only once revenue justifies it |

### If you genuinely need review data later

Apply for Glassdoor's enterprise partnership (expect a sales process and
enterprise pricing), or build your own reviews from your users, which is slow but
becomes an asset nobody can revoke.

---

## 3. Compliance points

- **India's DPDP Act 2023.** A CV is personal data. You need a privacy notice
  saying what you collect and why, a way to delete it, and a named contact.
  The product currently processes CVs in memory and stores none, which keeps
  this simple — do not add storage casually.
- **GDPR**, if any EU user signs up: lawful basis, deletion, export.
- **Terms of service** must state plainly that the tool is decision support,
  gives no guarantee of interviews or employment, and that its scores are not
  hiring predictions.
- **Attribution.** Display Adzuna as the source wherever its figures appear
  (the app does this) and follow whatever attribution their terms require.
- **Claims.** Do not copy competitor language like "85% match score" or "beat
  the ATS". You have not measured it, and under India's consumer protection
  rules unsubstantiated performance claims are a real risk.

---
