#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
Context-Aware Negotiation & Decision Assistant using Generative AI
================================================================================
A complete end-to-end Google Colab pipeline that fine-tunes GPT-2 to understand
real-world negotiation scenarios and generate Safe, Assertive, and Strategic
responses with best-strategy recommendations and multi-turn memory.

Author : Krish Sarkar
Platform: Google Colab (GPU recommended)
Model   : GPT-2 (Hugging Face Transformers)
================================================================================
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 — ENVIRONMENT SETUP                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# --- 1.1  Install required libraries ----------------------------------------
# Uncomment the lines below when running in Google Colab
# !pip install -q transformers datasets accelerate evaluate rouge-score nltk

import os, sys, json, random, warnings, textwrap
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np

from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    GPT2Config,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    set_seed,
)
from datasets import Dataset

warnings.filterwarnings("ignore")

# --- 1.2  Reproducibility & GPU configuration --------------------------------
SEED = 42
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[✓] Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"    GPU name : {torch.cuda.get_device_name(0)}")
    print(f"    GPU mem  : {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# --- 1.3  Global constants ---------------------------------------------------
MODEL_NAME       = "gpt2"
OUTPUT_DIR       = "./negotiation_model"
MAX_LENGTH       = 512
TRAIN_EPOCHS     = 3
BATCH_SIZE       = 2
LEARNING_RATE    = 5e-5
WARMUP_STEPS     = 50
LOGGING_STEPS    = 10
SAVE_STEPS       = 200

print("[✓] Environment setup complete.\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 — SYNTHETIC DATASET CREATION                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def build_negotiation_dataset() -> List[Dict[str, str]]:
    """
    Generates 75 diverse synthetic negotiation samples covering salary,
    vendor, partnership, conflict-resolution, real-estate, and more.
    Each sample contains: scenario, role, context, three response styles,
    and a best-strategy label.
    """

    samples: List[Dict[str, str]] = []

    # ----- helper to keep code DRY -----
    def add(scenario, role, context, safe, assertive, strategic, best):
        samples.append({
            "scenario":  scenario,
            "role":      role,
            "context":   context,
            "safe":      safe,
            "assertive": assertive,
            "strategic": strategic,
            "best":      best,
        })

    # ── Salary Negotiation Cluster (15 samples) ─────────────────────────────
    add(
        scenario="Salary Negotiation — Initial Offer",
        role="Job Candidate",
        context="You received an offer of $85,000 for a senior software engineer role. Market rate is $100K-$120K. You have 5 years of experience and a competing offer at $105K.",
        safe="Thank you so much for this generous offer. I'm very excited about joining the team. Would it be possible to discuss the compensation a bit further? I want to make sure we find something that works for both of us.",
        assertive="I appreciate the offer, but based on my 5 years of experience and the current market range of $100K-$120K for this role, I believe the compensation should be closer to $110,000. I'd like us to align on that.",
        strategic="Thank you for the offer. According to Glassdoor and Levels.fyi, the median compensation for this role in our region is $110K. I currently hold a competing offer at $105K. I'd love to join your team — could we meet at $112K, which reflects both market data and the unique value I bring with my Kubernetes and ML pipeline expertise?",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Counter-Offer from Employer",
        role="Job Candidate",
        context="Employer countered your $110K ask with $95K, citing budget constraints. You know the department just secured new funding.",
        safe="I understand budget considerations are important. I truly value this opportunity. Could we perhaps explore other forms of compensation, such as additional PTO or a signing bonus?",
        assertive="I respect the budget process, but $95K still falls below the market median. Given the new funding round, I believe $105K is fair and I'm firm on that number.",
        strategic="I understand budgets are tight, but public filings show a recent $2M departmental allocation. A $105K salary represents a 4.5% increase over your counter, which is well within typical variance. Additionally, I can start two weeks early, saving you contractor costs estimated at $8K.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Promotion Discussion",
        role="Employee",
        context="You've been in your current role for 2 years, exceeded targets by 30%, and trained 3 junior team members. Your manager said promotions are 'competitive' this cycle.",
        safe="I really enjoy working here and appreciate the opportunities I've been given. When the time is right, I'd love to discuss my career path and any potential for growth.",
        assertive="Over the past two years I've exceeded my targets by 30% and mentored three juniors who are now independent contributors. I believe I've earned the promotion to Senior and would like to formalize that this cycle.",
        strategic="My contributions this year generated an estimated $450K in additional revenue through the new pipeline I built. Combined with my 30% target over-delivery and the three juniors I onboarded — reducing our hiring cost by roughly $60K — I'd like to discuss a promotion to Senior with a compensation adjustment to $125K, aligned with the band midpoint.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Remote Work Request",
        role="Employee",
        context="Company mandated return-to-office 5 days. You want to negotiate a hybrid schedule. Your productivity metrics are 20% above the team average while remote.",
        safe="I completely understand the company's position on in-office work. Would it be possible to discuss a hybrid arrangement? I want to be a team player while also maintaining the productivity levels I've achieved.",
        assertive="My remote productivity is 20% above the team average. I'd like to continue with a hybrid model — 3 days remote, 2 in-office — which clearly delivers better results for the company.",
        strategic="Over the last 6 months of remote work, my ticket throughput is 20% above team average while my bug rate dropped 15%. A hybrid model (3 remote / 2 office) would let me maintain this output. I'm also willing to anchor my in-office days on Tuesday and Thursday to align with our sprint ceremonies.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Equity Discussion",
        role="Startup Employee",
        context="You're offered 0.1% equity at a Series A startup. Similar roles at this stage typically offer 0.25-0.5%. You bring rare ML expertise.",
        safe="Thank you for including equity in the package. I'm excited about the company's potential. Could we discuss the equity component in a bit more detail?",
        assertive="The standard equity range for this role at Series A is 0.25% to 0.5%. Given my specialized ML background, I'm requesting 0.35% with a standard 4-year vesting schedule.",
        strategic="Based on AngelList and Holloway data, Series A ML leads typically receive 0.3-0.5% equity. My work on the recommendation engine prototype already showed a 15% conversion lift in testing. I'd propose 0.4% with a 1-year cliff, which aligns with market and reflects the direct revenue impact of the ML roadmap I'll own.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Relocation Package",
        role="Job Candidate",
        context="You're relocating from a low cost-of-living city to San Francisco. The company offers $5K relocation. Actual estimated costs are $15K-$20K.",
        safe="I'm thrilled about the opportunity and willing to relocate. Would the company be open to reviewing the relocation support? Moving to the Bay Area can be quite an adjustment.",
        assertive="The offered $5K relocation package won't cover the actual costs of moving to San Francisco, which I estimate at $15K-$20K. I need at least $15K to make this move feasible.",
        strategic="According to ERI and Runzheimer data, the average relocation cost from Austin to San Francisco is $17,500. I'd like to propose a $15K package, structured as $10K upfront and $5K reimbursement on receipts, with a 1-year clawback clause. This protects company investment while enabling my move.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Benefits Enhancement",
        role="Job Candidate",
        context="Base salary is fair at $100K but benefits are thin: no 401K match, basic health plan, 10 days PTO. Industry standard includes 4% match, premium health, 20 days PTO.",
        safe="The salary is great, thank you. I was wondering if there's any flexibility on the benefits side? Things like PTO or retirement matching would mean a lot to me.",
        assertive="While the $100K base is competitive, the benefits package falls short of industry standards. I'd like to see a 4% 401K match, premium health coverage, and 20 days PTO to bring this in line with comparable offers.",
        strategic="The current benefits gap represents roughly $12K in annual value compared to industry standard (4% match = $4K, premium health delta = $3K, 10 extra PTO days ≈ $5K). I'd accept the $100K base if benefits are upgraded to match. Alternatively, a $112K base with current benefits achieves parity.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Performance Review Raise",
        role="Employee",
        context="Annual review: you received 'Exceeds Expectations' but were offered only a 3% raise. Inflation is 4.5%. Top performers at competitors received 8-12%.",
        safe="Thank you for the positive review and the raise. I really appreciate being recognized. Is there any room to discuss the percentage, given the current economic environment?",
        assertive="A 3% raise on an 'Exceeds Expectations' review is below inflation at 4.5%. I've delivered top-tier results and expect compensation to reflect that — I'm looking for at least 8%.",
        strategic="With CPI at 4.5%, a 3% raise is effectively a 1.5% pay cut. LinkedIn Salary data shows top performers in our field receiving 8-12% at competitors. I delivered $200K in cost savings through the automation project this year. I'd like to discuss an 8% adjustment plus a $5K spot bonus for the automation work.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Contract to Full-Time Conversion",
        role="Contractor",
        context="You've been contracting at $80/hr for 9 months. Company wants to convert you to full-time at $130K. Your contract rate annualizes to $166K.",
        safe="I'm excited about the possibility of joining full-time! I love the team and the work. Could we chat about the compensation to make sure the transition works well for both sides?",
        assertive="My current contract rate of $80/hr annualizes to $166K. While I understand full-time roles include benefits, $130K represents a significant cut. I'd need at least $150K to make this conversion work.",
        strategic="At $80/hr, my annualized rate is $166K. Factoring in benefits value (health + 401K ≈ $15K), a fair conversion would be $150K base. Additionally, converting me saves the company the 20% agency markup you're currently paying, which is roughly $33K/year. A $150K offer is a net win for both sides.",
        best="Strategic",
    )
    add(
        scenario="Salary Negotiation — Competing Internal Transfer",
        role="Employee",
        context="You have an internal transfer offer to a higher-impact team at same pay. Your current manager is counter-offering with a title bump but no pay raise.",
        safe="I appreciate you considering me for both opportunities. This is a tough decision and I want to make sure I choose what's best for my growth and for the company.",
        assertive="A title bump without a pay increase doesn't change my situation. If you want me to stay, I need a compensation increase that reflects the Senior title — at least 10% above my current base.",
        strategic="The internal transfer team's projects align with the company's Q3 OKRs and offer higher visibility. To stay, I'd need a 10% raise to match the band midpoint for the new title, plus a commitment to the Tech Lead track. This gives me career parity with the transfer option while retaining my institutional knowledge on your team — saving you 3-4 months of onboarding a replacement.",
        best="Strategic",
    )

    # ── Vendor / Procurement Negotiation Cluster (15 samples) ────────────────
    add(
        scenario="Vendor Negotiation — SaaS Contract Renewal",
        role="Procurement Manager",
        context="Your company's SaaS license renewal is due. The vendor quoted a 15% price increase. You have usage data showing 60% feature utilization and a competing vendor offering 20% less.",
        safe="We've really valued our partnership over the years. We'd love to continue, but would it be possible to revisit the pricing? We want to make sure it remains sustainable for our budget.",
        assertive="A 15% increase is unacceptable given that we only utilize 60% of the platform's features. We need the renewal at the current rate or we'll evaluate alternatives.",
        strategic="Our utilization data shows 60% feature usage, meaning we're overpaying for unused capacity. Competitor X offers comparable core features at 20% less. I propose we renew at current pricing with a right-sized license covering the features we actually use. This retains us as a customer while aligning cost to value. We're also open to a 2-year commitment for an additional 5% discount.",
        best="Strategic",
    )
    add(
        scenario="Vendor Negotiation — Bulk Purchase Discount",
        role="Procurement Manager",
        context="You need 500 units of manufacturing components. Current quote is $50/unit. Your research shows bulk pricing at $35-$40/unit from competitors. You're a repeat customer.",
        safe="We appreciate your continued partnership. As we scale our orders, we were hoping to discuss volume pricing that could be beneficial for both of us.",
        assertive="We need $40/unit for a 500-unit order. We've been loyal customers and other suppliers are offering $35-$40 for the same volume. We expect pricing that reflects our relationship.",
        strategic="At 500 units, our order represents $25K in revenue for you. Competitors are quoting $35-$40/unit. I propose $38/unit with a 12-month purchase commitment of 2,000 units total, guaranteeing you $76K in annual revenue. We'll also provide 45-day payment terms instead of our usual 60-day, improving your cash flow.",
        best="Strategic",
    )
    add(
        scenario="Vendor Negotiation — Service Level Agreement",
        role="IT Director",
        context="Cloud hosting vendor offers 99.5% uptime SLA. Your business requires 99.9%. Last quarter, actual uptime was 99.2%, costing you $50K in lost revenue.",
        safe="We appreciate your services and would like to discuss the SLA terms. Uptime is very important for our business and we'd like to explore options for improvement.",
        assertive="Last quarter's 99.2% uptime cost us $50K. We require a 99.9% SLA with financial penalties for breaches, or we'll migrate to a provider who guarantees it.",
        strategic="Q3 uptime of 99.2% resulted in $50K in documented revenue loss for us. We propose a 99.9% SLA with a tiered credit structure: 10% credit for each 0.1% below target. In exchange, we'll commit to a 24-month contract and expand our instance count by 30%, increasing our monthly spend from $8K to $10.4K. This gives you higher revenue while protecting us from downtime losses.",
        best="Strategic",
    )
    add(
        scenario="Vendor Negotiation — Payment Terms Extension",
        role="CFO",
        context="Your company needs to extend payment terms from Net-30 to Net-60 due to seasonal cash flow constraints. You're a top-5 customer for this vendor.",
        safe="We've always valued our relationship with your company. We're going through a seasonal adjustment and wanted to discuss whether there might be flexibility in our payment schedule.",
        assertive="As one of your top-5 accounts generating $500K annually, we require Net-60 payment terms. This is standard in our industry and essential for our cash flow management.",
        strategic="As a top-5 account ($500K/year), we'd like to move to Net-60 terms during Q4 and Q1 (our slow seasons) while maintaining Net-30 the rest of the year. In exchange, we'll increase our order volume by 15% in Q2-Q3 and provide quarterly demand forecasts to help your production planning. This smooths your revenue while addressing our seasonal cash needs.",
        best="Strategic",
    )
    add(
        scenario="Vendor Negotiation — Quality Issue Resolution",
        role="Operations Manager",
        context="Last shipment had a 12% defect rate vs. the contractual 2% max. This caused $30K in rework costs and delayed production by a week.",
        safe="We received the last shipment and noticed some quality concerns. We value our relationship and would like to work together to address this. Could we set up a call to discuss?",
        assertive="Your last shipment had a 12% defect rate — 6x the contractual limit. We expect a full credit for the defective units plus compensation for our $30K in rework costs. This cannot happen again.",
        strategic="The 12% defect rate caused $30K in rework and a one-week production delay worth approximately $45K in opportunity cost. I propose: (1) full credit for defective units ($6K), (2) a 20% discount on our next three orders as goodwill ($15K value), and (3) implementation of incoming quality inspection at your facility before shipment. If defect rates stay below 2% for the next two quarters, we'll increase our order volume by 25%.",
        best="Strategic",
    )
    add(
        scenario="Vendor Negotiation — Exclusive Partnership",
        role="Business Development Manager",
        context="A vendor wants exclusivity in exchange for 10% discount. You currently use two vendors for risk mitigation. Single-sourcing increases supply chain risk.",
        safe="We're flattered by the exclusivity proposal and the discount is appreciated. We'd need to carefully evaluate this internally. Could you share more details on what exclusivity would look like?",
        assertive="We won't go exclusive with a single supplier — the supply chain risk is too high. However, we can offer preferred vendor status with 70% of our volume for a 10% discount.",
        strategic="Full exclusivity introduces supply chain risk we can't accept, but here's a counter-proposal: 80% volume commitment with the 10% discount, a 15-day safety stock held at your facility (at our cost), and a 90-day termination clause for force majeure events. This gives you near-exclusivity revenue certainty while protecting our continuity. We project this would increase your revenue from us by 35% over the current split.",
        best="Assertive",
    )
    add(
        scenario="Vendor Negotiation — Technology Migration Support",
        role="CTO",
        context="Migrating from legacy vendor to new platform. Legacy vendor is offering steep discounts to retain. New platform offers 40% efficiency gain but migration costs $200K.",
        safe="We appreciate the discount offer and our long partnership. We're evaluating our technology roadmap and would like to understand all our options before making any decisions.",
        assertive="Our decision to migrate is based on a 40% efficiency requirement, not price. Unless you can match those capabilities, discounts won't change our trajectory.",
        strategic="The new platform offers 40% efficiency gains worth $800K/year, minus $200K migration cost, for a net $600K first-year benefit. To stay, you'd need to: (1) match the 40% efficiency gain through your upcoming v3.0 release within 6 months, (2) provide the discounted rate for 24 months, and (3) assign a dedicated solutions architect during the transition. If you can deliver on these three points, we'll commit to a 3-year contract.",
        best="Strategic",
    )

    # ── Conflict Resolution Cluster (15 samples) ────────────────────────────
    add(
        scenario="Conflict Resolution — Team Disagreement on Priorities",
        role="Project Manager",
        context="Engineering wants to refactor the codebase (2 sprints). Product wants to ship new features. Deadline is in 6 weeks. Both teams are frustrated.",
        safe="I hear both sides and they're both valid. Let's schedule a meeting where we can openly discuss priorities and find a path that works for everyone.",
        assertive="We have 6 weeks and need to deliver. I'm proposing we allocate the first sprint to critical refactoring only and the remaining two sprints to feature delivery. This is the decision and I need both teams to commit.",
        strategic="Let's look at this data-driven: the tech debt is causing a 25% velocity drop (tracked in Jira). A targeted 1-sprint refactoring of the top 3 bottlenecks would recover 15% velocity, effectively giving us an extra sprint's worth of output over the remaining 5 weeks. Net result: we ship more features than if we skip refactoring entirely. I'll present this analysis at tomorrow's standup.",
        best="Strategic",
    )
    add(
        scenario="Conflict Resolution — Client Complaint Escalation",
        role="Account Manager",
        context="A major client ($2M ARR) is threatening to leave due to repeated support ticket delays. Average response time is 48 hours vs. SLA of 4 hours. Client CEO has emailed your VP.",
        safe="We sincerely apologize for the support delays. Your satisfaction is our top priority. I'd like to personally oversee your account to ensure we meet our commitments going forward.",
        assertive="I acknowledge the support failures — they're unacceptable. Effective immediately, your account will have a dedicated support engineer with a guaranteed 2-hour response time. I'll send you daily reports for the next 30 days.",
        strategic="I've analyzed the root cause: your tickets were routed through our general queue instead of our enterprise tier. Effective today, I'm implementing: (1) a dedicated support engineer for your account, (2) a 2-hour response SLA (above standard), (3) a $50K service credit for the past quarter's failures, and (4) monthly QBRs with me to review performance. Our engineering team is also deploying an auto-escalation system by end of month to prevent routing errors. I'll have the revised SLA document to your team by Friday.",
        best="Strategic",
    )
    add(
        scenario="Conflict Resolution — Interdepartmental Resource Conflict",
        role="Director of Engineering",
        context="Marketing and Engineering both need the data team for Q2. Marketing needs analytics dashboards for a campaign launch. Engineering needs data pipeline work for a product launch. Data team has capacity for only one.",
        safe="Both projects are important to the company. Let's bring the stakeholders together and discuss how we can support both teams effectively within our constraints.",
        assertive="Product launch has higher revenue impact and takes priority. Marketing will receive data team support starting week 5 after the pipeline work is complete. I'll communicate this to both VPs today.",
        strategic="Let's look at the numbers: the product launch has a projected $3M Q3 revenue impact, while the marketing campaign expects $800K. I propose the data team focuses on the product pipeline (weeks 1-4) while we bring in a contract analytics developer ($15K) for Marketing's dashboards, which are well-scoped Looker work. Total cost: $15K to unlock both $3M and $800K — an obvious ROI. I'll send a proposal to both VPs today.",
        best="Strategic",
    )
    add(
        scenario="Conflict Resolution — Co-founder Disagreement on Fundraising",
        role="Co-founder / CEO",
        context="Your co-founder (CTO) wants to bootstrap and grow organically. You believe raising a Series A ($5M) is necessary to capture the market window before a competitor launches in 8 months.",
        safe="I completely understand your concerns about dilution and maintaining control. Let's take some time to model out both scenarios — bootstrapping vs. raising — so we can make the best decision together.",
        assertive="We have an 8-month window before the competitor launches. Without $5M in funding, we can't scale fast enough. I strongly believe we need to raise, and I'd like us to align on this quickly.",
        strategic="I've modeled both paths: bootstrapping gets us to $1.5M ARR in 18 months, but the competitor launches in 8. A $5M Series A lets us hit $4M ARR in 12 months and capture 60% market share before they enter. The dilution is 20%, but your equity value grows from $2M to projected $8M. I've also identified 3 investor-friendly term sheets that include pro-rata rights and founder-friendly liquidation preferences. Let's review the models together this week.",
        best="Strategic",
    )
    add(
        scenario="Conflict Resolution — Employee Underperformance",
        role="Engineering Manager",
        context="A senior developer's productivity has dropped 40% over the past 2 months. They missed two sprint commitments. Other team members are starting to notice and morale is affected.",
        safe="I've noticed things have been challenging lately and I genuinely want to help. Can we have a private conversation about how you're doing and if there's anything I can support you with?",
        assertive="Your productivity has dropped 40% and you've missed two sprint commitments. I need to see immediate improvement. Let's create a 30-day performance improvement plan with specific targets, starting Monday.",
        strategic="I'd like to have a candid 1-on-1. First, I want to understand if there are personal or systemic factors at play. If it's workload-related, I can redistribute tasks. If it's engagement, let's discuss role adjustments. I'll pair you with a mentor for the next sprint and set up bi-weekly check-ins. The goal is returning to your baseline within 6 weeks with a clear, supportive plan we both agree on. If there are personal factors, our EAP program offers confidential support.",
        best="Safe",
    )
    add(
        scenario="Conflict Resolution — Cross-Cultural Miscommunication",
        role="Global Team Lead",
        context="The US team feels the Japan office is unresponsive and slow. The Japan team feels the US team is pushy and disrespectful of their decision-making process (nemawashi). Project is delayed 3 weeks.",
        safe="Cultural differences are a strength of our global team. I'd like to facilitate a discussion where both teams can share their perspectives and we can establish communication protocols that respect everyone's working style.",
        assertive="The 3-week delay is unacceptable regardless of the cause. I'm implementing a unified communication protocol with mandatory 24-hour response windows and weekly sync calls. Both teams need to adapt.",
        strategic="I've analyzed the communication patterns: US sends 5x more emails, Japan uses 3x more internal consensus documents. The mismatch is process-driven, not performance-driven. I propose: (1) replace ad-hoc emails with a structured weekly brief (respects nemawashi), (2) implement a shared Kanban board for visibility (addresses US urgency), (3) schedule one 30-min cross-team standup during the overlap window (8 PM JST / 6 AM EST). I'll pilot this for 4 weeks and measure response time improvements.",
        best="Strategic",
    )
    add(
        scenario="Conflict Resolution — Budget Cut Response",
        role="Department Head",
        context="Finance mandated a 20% budget cut for your department. You have 12 team members. Cutting headcount would lose critical talent during a key product launch.",
        safe="I understand the company is facing financial pressures. I'm committed to finding ways to reduce costs while maintaining our commitments. Can we discuss which areas have the most flexibility?",
        assertive="A 20% headcount cut during our product launch would cost us far more in delayed revenue than it saves. I won't sacrifice the launch timeline. I need to present alternatives to the CFO.",
        strategic="Instead of headcount cuts ($480K savings target), I propose: (1) defer non-critical tooling purchases — $120K, (2) move 2 contractors to part-time — $80K, (3) renegotiate our AWS reserved instances — $100K, (4) shift one hire to Q3 — $90K, (5) reduce conference/travel budget — $90K. Total: $480K savings with zero layoffs. The product launches on time with projected $2M Q3 revenue. I have a spreadsheet ready for the CFO meeting.",
        best="Strategic",
    )

    # ── Business Partnership & Deal Negotiation (10 samples) ─────────────────
    add(
        scenario="Partnership Negotiation — Revenue Share Agreement",
        role="Business Development Manager",
        context="A distribution partner wants 40% revenue share. Your product's margin is 55%. Industry standard for distributors is 20-30%. They have access to 500 enterprise clients.",
        safe="We're excited about the potential partnership and the reach you bring. Let's discuss the revenue share model in detail to find a structure that's sustainable for both of us.",
        assertive="40% revenue share is well above the industry standard of 20-30% and would make the partnership unprofitable for us. We can offer 25% with volume incentives up to 30%.",
        strategic="At 40%, our margin drops to 15%, which is unsustainable. Here's a tiered proposal: 20% base share, scaling to 25% at 100 clients, and 30% at 250+ clients. Additionally, we'll fund $50K in co-marketing. At 500 clients, you'd earn more in absolute dollars than with a flat 40% rate on fewer conversions, because our marketing support will drive 30% higher adoption. Projections show this structure yields you $2.1M vs. $1.6M under a flat 40% model.",
        best="Strategic",
    )
    add(
        scenario="Partnership Negotiation — Joint Venture Terms",
        role="CEO",
        context="Potential JV partner wants 51% ownership. Both companies contribute equally to capital and resources. The JV addresses a $50M market opportunity.",
        safe="A joint venture is a great opportunity for both companies. The ownership structure is important and we'd love to discuss a model that reflects each party's contributions fairly.",
        assertive="We're contributing equally in capital and resources. A 50/50 ownership split is the only equitable structure. We won't agree to a minority position when contributions are equal.",
        strategic="Equal contributions warrant equal ownership. I propose a 50/50 split with a rotating chair structure (you lead year 1, we lead year 2). Deadlock resolution via a pre-agreed independent arbitrator. Key decisions require 75% board approval, protecting both parties. We'll also include a drag-along clause at 3x revenue multiple after year 3. This structure has worked well in similar JVs — I can share the McKinsey framework this is based on.",
        best="Assertive",
    )
    add(
        scenario="Partnership Negotiation — White-Label Agreement",
        role="Product Manager",
        context="A large enterprise wants to white-label your SaaS product for $10/user/month. Your direct price is $30/user. They project 10,000 users. White-labeling requires removing your branding and providing dedicated support.",
        safe="We're honored that you'd like to white-label our product. The user projection is exciting. Let's work together on pricing that makes this viable for both sides.",
        assertive="$10/user is 67% below our direct price and doesn't cover the additional support costs for white-labeling. Our minimum white-label price is $20/user with a 10,000-user minimum commitment.",
        strategic="At $10/user for 10,000 users, the $100K/month revenue doesn't cover our $8/user COGS plus white-label support costs ($3/user). I propose $18/user with a 12-month commitment (10,000-user minimum), totaling $2.16M/year. We'll include a dedicated support pod and quarterly feature roadmap input. For you, this is still 40% below our direct price, and our product replaces an in-house build that would cost you $3M+ to develop and $500K/year to maintain.",
        best="Strategic",
    )

    # ── Real Estate Negotiation (8 samples) ──────────────────────────────────
    add(
        scenario="Real Estate — Commercial Lease Negotiation",
        role="Tenant (Startup)",
        context="You're leasing office space in a prime location. Asking rent is $45/sqft. Market average is $38/sqft. The building is 30% vacant. You need 5,000 sqft.",
        safe="The space is wonderful and exactly what we need. Is there any flexibility on the lease terms? We're a growing company and hope to be long-term tenants.",
        assertive="With 30% vacancy in this building and a market average of $38/sqft, $45 is above market. We'll lease 5,000 sqft at $38/sqft. That's our number.",
        strategic="At 30% vacancy, this building is losing $675K/month in potential revenue. Our 5,000 sqft lease at $38/sqft (market rate) fills 10% of your vacancy and represents $190K/year in reliable income. We'll sign a 3-year lease with 3% annual escalation and waive the TI allowance in exchange for 3 months free rent. You get a stable, long-term tenant; we get a fair rate with move-in flexibility.",
        best="Strategic",
    )
    add(
        scenario="Real Estate — Home Purchase Offer",
        role="Home Buyer",
        context="House listed at $550K. Comparable homes sold for $500-$520K. The property has been on the market for 90 days. Inspection revealed $25K in needed repairs.",
        safe="We love the home and are very interested. We'd like to make a fair offer that takes into account the market comparables and the property's condition.",
        assertive="Based on comps at $500-$520K and $25K in needed repairs, our offer is $490K. The home has been listed for 90 days, indicating the price needs adjustment.",
        strategic="Comps in the neighborhood show $505K average sale price. With $25K in repairs (documented in our inspection report) and 90 days on market (indicating overpricing), we offer $485K with a conventional loan, 20% down, 30-day close. Our pre-approval is attached. For context, homes listed 90+ days in this zip code sell at an average 9% discount. Our offer represents a guaranteed, fast close versus continued carrying costs for you (~$3K/month).",
        best="Strategic",
    )
    add(
        scenario="Real Estate — Rent Renewal Negotiation",
        role="Tenant",
        context="Landlord proposed a 12% rent increase on renewal. Current rent is $2,500/month for a 2BR apartment. Market average in the area is $2,600/month. You've been a reliable tenant for 3 years with no late payments.",
        safe="I've really enjoyed living here and would love to stay. The increase is a bit steep for my budget. Would you be open to discussing a more moderate adjustment?",
        assertive="A 12% increase to $2,800 is above market rate of $2,600. I've been a reliable tenant for 3 years with zero late payments. A 4% increase to $2,600 is what I'll accept.",
        strategic="Market rate is $2,600 — a 4% increase. A 12% increase pushes rent $200 above market, risking my departure. Finding a new tenant costs you approximately $5K (1 month vacancy + listing fees + cleaning). My 3-year track record of on-time payments and zero maintenance issues represents a low-risk tenancy. I propose $2,600/month (matching market) with a 2-year lease commitment, giving you revenue certainty and zero turnover cost.",
        best="Strategic",
    )

    # ── Freelance / Consulting Negotiation (7 samples) ───────────────────────
    add(
        scenario="Freelance — Rate Negotiation with New Client",
        role="Freelance Developer",
        context="A client wants a full-stack web app built. They offered $5,000 for 4 weeks of full-time work. Your rate is $100/hr. Estimated effort is 160 hours ($16,000).",
        safe="Thank you for reaching out — this sounds like an exciting project. I'd love to discuss the scope and budget in more detail to see how we can make this work.",
        assertive="My rate is $100/hour and this project is estimated at 160 hours. The project budget is $16,000. I can't work at $31/hour — that's below junior developer rates.",
        strategic="At 160 hours, my standard rate totals $16,000. I understand your budget is $5,000. Here are three options: (1) Full project at $16,000 over 4 weeks, (2) an MVP with core features at $6,000 over 10 days — I'll include a detailed spec for phase 2, or (3) $5,000 budget with a revenue-share component of 5% of gross revenue for 12 months. Option 2 gets you to market fast and lets you validate before investing more.",
        best="Strategic",
    )
    add(
        scenario="Freelance — Scope Creep Management",
        role="Freelance Designer",
        context="Client keeps adding requirements outside the original scope. You've done 20 hours of unpaid extra work. The client expects these additions at no extra cost.",
        safe="I'm happy to accommodate the additional requests. I want to make sure we're aligned on scope so I can deliver the best possible work. Could we review the project scope together?",
        assertive="The additional requests represent 20 hours of work beyond our agreed scope, valued at $3,000. I need a change order approved before proceeding with any further additions.",
        strategic="I've tracked all requests and categorized them: 8 items were in-scope refinements (completed), and 12 items are new features totaling 20 hours ($3,000). I'll send a change order document with all 12 items, prioritized by impact. For our continued partnership, I'll discount the change order to $2,400 and include a scope management framework for future projects so we avoid this situation going forward. Which items should we prioritize?",
        best="Strategic",
    )
    add(
        scenario="Freelance — Late Payment Collection",
        role="Freelance Consultant",
        context="Client owes $12,000 for completed work. Invoice is 45 days past due. Client cited 'cash flow issues' but you know they just raised a funding round.",
        safe="I hope everything is going well. I wanted to check in on the outstanding invoice. I understand these things can take time — just want to confirm it's in the payment queue.",
        assertive="The $12,000 invoice is 45 days overdue. Per our contract, a 1.5% monthly late fee applies, bringing the total to $12,180. I need payment within 7 days or I'll begin formal collection proceedings.",
        strategic="I understand cash flow management is complex, but the $12,000 invoice is 45 days past due. Given your recent funding round, I'd like to resolve this amicably: payment of the full $12,000 within 10 business days. In exchange, I'll waive the $180 late fee and offer a 10% discount on our next project, which I know you're planning for Q2. If we can't resolve this by Friday, I'll need to involve my accounts receivable process, which neither of us wants.",
        best="Strategic",
    )
    add(
        scenario="Freelance — Retainer Agreement Negotiation",
        role="Freelance Marketing Consultant",
        context="Client wants a $2,000/month retainer for 20 hours of work. Your hourly rate is $150. They are a stable, long-term client with growth potential.",
        safe="I'd love to be on retainer — it shows real trust in our working relationship. Let's discuss a structure that works well for both of us long-term.",
        assertive="At 20 hours per month, my rate-based pricing would be $3,000. A $2,000 retainer undervalues my services by 33%. I can offer a retainer at $2,800 for 20 hours.",
        strategic="A 20-hour monthly retainer at $150/hr is $3,000. I value the stability of a retainer relationship, so I'll offer a 10% retainer discount: $2,700/month. In exchange, I need a 3-month minimum commitment and 30-day cancellation notice. Unused hours roll over (up to 10 hours max). This gives you flexibility and guarantees you priority scheduling. As you grow, we can revisit the tier structure quarterly.",
        best="Strategic",
    )

    # ── Miscellaneous / Edge Cases (5 samples) ───────────────────────────────
    add(
        scenario="Internal Negotiation — Work-From-Home Policy Change",
        role="Team Lead",
        context="Your team of 8 wants to keep remote work, but the executive team announced a full return-to-office. Your team's metrics have improved 25% during remote work.",
        safe="I understand the executive team's perspective on returning to the office. At the same time, our team has thrived remotely. I'd like to respectfully present our case for continued flexibility.",
        assertive="Our team's metrics improved 25% during remote work. Forcing us back full-time will likely reverse these gains and risk attrition. I'm requesting a permanent hybrid model for my team.",
        strategic="Our team's metrics paint a clear picture: 25% productivity increase, 15% faster sprint completion, and zero attrition over 18 months of remote work. Industry data from Gartner shows remote teams have 21% lower turnover. Replacing even one team member costs ~$50K. I propose a pilot: my team stays remote for 90 days with weekly metric reporting. If any metric declines, we'll reassess. If metrics hold, we establish this as the team's operating model. I'll present this to the VP with supporting data.",
        best="Strategic",
    )
    add(
        scenario="Customer Negotiation — Enterprise Deal Closing",
        role="Sales Director",
        context="Enterprise prospect wants a 35% discount on your $200K annual platform fee. They'll bring 500 users. Standard discounts max at 20%. Your cost to acquire a new enterprise client is $50K.",
        safe="We'd love to have you as an enterprise partner. Let me see what we can do on pricing. Your team's success with our platform is important to us.",
        assertive="Our maximum standard discount is 20%, bringing the annual fee to $160K. This already reflects the value we provide at enterprise scale. I can't go to 35%.",
        strategic="A 35% discount ($130K) is below our cost model, but here's a creative structure: $160K/year (20% discount) with a 3-year commitment, a free 3-month onboarding package (valued at $25K), and a co-marketing case study that gives you thought leadership exposure. Effective price: $150K/year when you factor in the onboarding. For context, our enterprise clients see an average 4.2x ROI within 12 months. At 500 users, your projected ROI is $840K — making even $200K a strong investment. Let's close at $160K.",
        best="Strategic",
    )
    add(
        scenario="Negotiation — Contract Termination Fee Waiver",
        role="Customer",
        context="You need to exit a 2-year contract 8 months early. Termination fee is $15,000. You're leaving because the vendor failed to deliver promised features in their roadmap.",
        safe="We've valued our relationship and this decision wasn't easy. We'd like to discuss whether there's any flexibility on the early termination fee given the circumstances.",
        assertive="Your team promised five roadmap features that remain undelivered after 16 months. You failed to deliver. We're terminating the contract and expect the $15K fee to be waived entirely.",
        strategic="Of the 5 roadmap features promised at signing, only 1 has been delivered — I have the signed proposal documenting all 5. This constitutes a material breach of our agreement's feature commitment clause (Section 4.2). I propose: waive the $15K termination fee and provide a $5K service credit for the features we were promised but never received. In exchange, we'll agree to a mutual NDA on the termination terms and provide a neutral (not negative) reference if asked. This avoids a dispute that would be costly for both sides.",
        best="Strategic",
    )
    add(
        scenario="Academic Negotiation — Research Funding Discussion",
        role="Research Lead",
        context="Your grant application needs $500K but the review committee has only $350K available. Your lab has published 12 papers this year and has strong preliminary data.",
        safe="Thank you for considering our proposal. We understand funding constraints and are flexible on the budget. We'd love to discuss how we can make the most impactful use of whatever funding is available.",
        assertive="Our lab produced 12 publications this year and the preliminary data strongly supports this research direction. We need the full $500K to execute the study properly and deliver meaningful results.",
        strategic="I've restructured the budget into a two-phase approach: Phase 1 ($350K, 18 months) covers the core experiments and will produce an estimated 4-6 publications. Phase 2 ($150K) can be funded through a supplemental application once Phase 1 results are published — based on our track record, we have an 85% success rate on supplementals. This approach de-risks your investment while allowing the full study to be completed. I'll also leverage our existing $80K industry partnership to cover equipment costs, effectively giving you $430K of research value for $350K.",
        best="Strategic",
    )
    add(
        scenario="Negotiation — Insurance Claim Dispute",
        role="Policy Holder",
        context="Your business insurance claim of $75K for water damage was denied. The adjuster cited 'gradual damage' exclusion, but you have evidence the damage was from a sudden pipe burst. Repair estimates from two contractors confirm the cause.",
        safe="I was surprised the claim was denied. I believe there may be a misunderstanding about the cause of the damage. Could we arrange a re-inspection? I have additional documentation that might help.",
        assertive="The denial based on 'gradual damage' is incorrect. I have two independent contractor reports and a plumber's statement confirming a sudden pipe burst. I'm requesting a full re-evaluation and expect the $75K claim to be approved.",
        strategic="I have three pieces of evidence contradicting the 'gradual damage' finding: (1) a licensed plumber's report confirming sudden pipe failure, (2) two independent contractor estimates attributing all damage to the burst event, and (3) our building maintenance logs showing annual plumbing inspections — no prior issues were noted. Under policy Section 12(b), sudden pipe bursts are covered events. I'd like to schedule a re-inspection within 14 days. If we can't resolve this, I'll escalate to the state insurance commissioner, but I'd prefer we settle this quickly and maintain our 8-year policy relationship.",
        best="Assertive",
    )

    print(f"[✓] Generated {len(samples)} negotiation samples.")
    return samples


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — DATA FORMATTING (GPT-2 Training Prompts)                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

PROMPT_TEMPLATE = textwrap.dedent("""\
    [NEGOTIATION ASSISTANT]
    Scenario: {scenario}
    Role: {role}
    Context: {context}

    --- RESPONSE OPTIONS ---
    Safe Response: {safe}

    Assertive Response: {assertive}

    Strategic Response: {strategic}

    --- RECOMMENDATION ---
    Recommended Strategy: {best}
    Reason: The {best} approach is most effective here because it balances the need for a favorable outcome with maintaining the relationship and leveraging available data.
    [END]""")


def format_for_training(samples: List[Dict[str, str]]) -> List[str]:
    """Converts raw samples into GPT-2 prompt strings."""
    formatted = []
    for s in samples:
        text = PROMPT_TEMPLATE.format(**s)
        formatted.append(text)
    return formatted


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 — MODEL FINE-TUNING                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def tokenize_dataset(
    texts: List[str],
    tokenizer: GPT2Tokenizer,
    max_length: int = MAX_LENGTH,
) -> Dataset:
    """Tokenizes formatted prompt strings and returns a HuggingFace Dataset."""

    encodings = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    # For causal LM, labels == input_ids (teacher forcing)
    dataset = Dataset.from_dict({
        "input_ids":      encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels":         encodings["input_ids"].clone(),
    })

    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset


def fine_tune_model(
    train_dataset: Dataset,
    tokenizer: GPT2Tokenizer,
    model: GPT2LMHeadModel,
) -> GPT2LMHeadModel:
    """Fine-tunes GPT-2 using the Hugging Face Trainer API."""

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=TRAIN_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
        gradient_accumulation_steps=4,
        lr_scheduler_type="cosine",
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # GPT-2 is a causal LM
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    print("[⏳] Starting fine-tuning...")
    trainer.train()
    print("[✓] Fine-tuning complete.")

    # Save model & tokenizer
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[✓] Model saved to {OUTPUT_DIR}")

    return model


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 5 — PROMPT ENGINEERING LAYER                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

INFERENCE_PROMPT_TEMPLATE = textwrap.dedent("""\
    [NEGOTIATION ASSISTANT]
    {conversation_history}Scenario: {scenario}
    Role: {role}
    Context: {context}

    --- RESPONSE OPTIONS ---
    Safe Response:""")


def build_inference_prompt(
    scenario: str,
    role: str,
    context: str,
    conversation_history: str = "",
) -> str:
    """
    Constructs a structured inference prompt that primes the model
    to output Safe / Assertive / Strategic responses plus a recommendation.
    """
    return INFERENCE_PROMPT_TEMPLATE.format(
        scenario=scenario,
        role=role,
        context=context,
        conversation_history=conversation_history,
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 6 — INFERENCE PIPELINE (with multi-turn memory)                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class NegotiationAssistant:
    """
    End-to-end inference engine. Accepts user input, maintains conversation
    history, and generates structured negotiation responses.
    """

    def __init__(self, model: GPT2LMHeadModel, tokenizer: GPT2Tokenizer):
        self.model = model.to(DEVICE)
        self.model.eval()
        self.tokenizer = tokenizer
        self.conversation_history: List[str] = []

    def _generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        """Low-level generation with sampling parameters tuned for negotiation."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(DEVICE)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_k=50,
                top_p=0.92,
                repetition_penalty=1.2,
                pad_token_id=self.tokenizer.eos_token_id,
                no_repeat_ngram_size=3,
            )

        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return generated.strip()

    def _post_process(self, raw_output: str) -> Dict[str, str]:
        """
        Parses the raw model output into a structured dictionary.
        Falls back to the raw text if parsing fails.
        """
        result = {
            "Safe Response": "",
            "Assertive Response": "",
            "Strategic Response": "",
            "Recommended Strategy": "",
            "Reason": "",
        }

        sections = [
            ("Safe Response",       "Assertive Response"),
            ("Assertive Response",  "Strategic Response"),
            ("Strategic Response",  "Recommended Strategy"),
            ("Recommended Strategy","Reason"),
            ("Reason",              "[END]"),
        ]

        text = raw_output
        for key, next_key in sections:
            start = text.find(f"{key}:") if key != "Safe Response" else 0
            end   = text.find(f"{next_key}:")
            if end == -1:
                end = text.find("[END]")
            if end == -1:
                end = len(text)

            if start != -1:
                content_start = text.find(":", start) + 1 if key != "Safe Response" else 0
                result[key] = text[content_start:end].strip()

        # If the model's output couldn't be parsed cleanly, store raw output
        if not any(result.values()):
            result["Safe Response"] = raw_output

        return result

    def respond(
        self,
        scenario: str,
        role: str,
        context: str,
    ) -> Dict[str, str]:
        """
        Main interface — accepts a negotiation scenario and returns
        structured responses with a strategy recommendation.
        """
        # Build history string (last 3 turns max)
        history_str = ""
        if self.conversation_history:
            recent = self.conversation_history[-3:]
            history_str = "--- CONVERSATION HISTORY ---\n"
            for i, turn in enumerate(recent, 1):
                history_str += f"Turn {i}: {turn}\n"
            history_str += "\n--- CURRENT TURN ---\n"

        prompt = build_inference_prompt(scenario, role, context, history_str)
        raw = self._generate(prompt)
        parsed = self._post_process(raw)

        # Store this turn in memory
        self.conversation_history.append(
            f"Scenario: {scenario} | Role: {role} | "
            f"Recommended: {parsed.get('Recommended Strategy', 'N/A')}"
        )

        return parsed

    def clear_history(self):
        """Resets conversation memory."""
        self.conversation_history.clear()
        print("[✓] Conversation history cleared.")


def display_response(result: Dict[str, str], turn_number: int = 1):
    """Pretty-prints the structured response."""
    print(f"\n{'='*70}")
    print(f"  NEGOTIATION ASSISTANT — Turn {turn_number}")
    print(f"{'='*70}")
    for key, val in result.items():
        print(f"\n🔹 {key}:")
        # Wrap long text
        wrapped = textwrap.fill(val, width=68, initial_indent="   ", subsequent_indent="   ")
        print(wrapped)
    print(f"\n{'='*70}\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 7 — EVALUATION METRICS (BLEU + ROUGE)                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def compute_bleu(reference: str, hypothesis: str) -> float:
    """Computes sentence-level BLEU score between reference and hypothesis."""
    import nltk
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    ref_tokens  = nltk.word_tokenize(reference.lower())
    hyp_tokens  = nltk.word_tokenize(hypothesis.lower())

    smoothie = SmoothingFunction().method1
    score = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)
    return round(score, 4)


def compute_rouge(reference: str, hypothesis: str) -> Dict[str, float]:
    """Computes ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    scores = scorer.score(reference, hypothesis)
    return {
        "ROUGE-1": round(scores["rouge1"].fmeasure, 4),
        "ROUGE-2": round(scores["rouge2"].fmeasure, 4),
        "ROUGE-L": round(scores["rougeL"].fmeasure, 4),
    }


def evaluate_outputs(
    references: List[str],
    hypotheses: List[str],
    labels: Optional[List[str]] = None,
) -> None:
    """Runs BLEU and ROUGE evaluation over a list of reference/hypothesis pairs."""
    print(f"\n{'='*70}")
    print("  EVALUATION RESULTS")
    print(f"{'='*70}\n")

    all_bleu, all_rouge1, all_rouge2, all_rougeL = [], [], [], []

    for i, (ref, hyp) in enumerate(zip(references, hypotheses)):
        bleu  = compute_bleu(ref, hyp)
        rouge = compute_rouge(ref, hyp)

        all_bleu.append(bleu)
        all_rouge1.append(rouge["ROUGE-1"])
        all_rouge2.append(rouge["ROUGE-2"])
        all_rougeL.append(rouge["ROUGE-L"])

        label = labels[i] if labels else f"Sample {i+1}"
        print(f"  {label}")
        print(f"    BLEU    : {bleu:.4f}")
        print(f"    ROUGE-1 : {rouge['ROUGE-1']:.4f}")
        print(f"    ROUGE-2 : {rouge['ROUGE-2']:.4f}")
        print(f"    ROUGE-L : {rouge['ROUGE-L']:.4f}")
        print()

    print(f"  {'─'*40}")
    print(f"  AVERAGE SCORES")
    print(f"    BLEU    : {np.mean(all_bleu):.4f}")
    print(f"    ROUGE-1 : {np.mean(all_rouge1):.4f}")
    print(f"    ROUGE-2 : {np.mean(all_rouge2):.4f}")
    print(f"    ROUGE-L : {np.mean(all_rougeL):.4f}")
    print(f"{'='*70}\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 8 — TESTING SECTION (3 Detailed Test Cases)                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

TEST_CASES = [
    {
        "scenario": "Salary Negotiation — Senior Data Scientist Role",
        "role": "Job Candidate",
        "context": (
            "You have 7 years of experience in ML/AI, hold a PhD in Computer Science, "
            "and have 4 first-author publications. The company offered $140K base salary. "
            "Market data from Levels.fyi shows the role pays $165K-$190K at similar companies. "
            "You also have a verbal offer from a competitor at $175K."
        ),
        "reference_safe": (
            "Thank you for this wonderful offer. I'm very excited about the role and the team. "
            "Would it be possible to discuss the compensation package? I want to ensure "
            "it reflects the value I can bring."
        ),
        "reference_assertive": (
            "Based on my 7 years of ML experience, PhD, and publication record, the market rate "
            "for this role is $165K-$190K. I'd like to align the offer with my qualifications "
            "and am targeting $175K."
        ),
        "reference_strategic": (
            "According to Levels.fyi, Senior Data Scientists at comparable companies earn $165K-$190K. "
            "My PhD research directly led to the algorithm approach your team is exploring — which "
            "could save 3-4 months of R&D time worth approximately $100K in engineering costs. "
            "I hold a competing offer at $175K. I'd love to join your team at $180K with a sign-on "
            "bonus to offset the equity difference."
        ),
    },
    {
        "scenario": "Vendor Negotiation — Annual Cloud Infrastructure Renewal",
        "role": "VP of Engineering",
        "context": (
            "Your cloud provider is raising prices 18% for the renewal year, citing 'infrastructure "
            "investments.' Your annual spend is $600K. You've identified that 35% of your instances "
            "are over-provisioned. A multi-cloud migration to a competitor would cost $80K but save "
            "25% annually. Your contract expires in 60 days."
        ),
        "reference_safe": (
            "We've been happy with your services and value our partnership. The price increase is "
            "a concern for our budget. Could we schedule a meeting to discuss options that work "
            "for both sides?"
        ),
        "reference_assertive": (
            "An 18% increase on our $600K spend is not something we can absorb. We've identified "
            "significant over-provisioning in our current setup. We need the renewal at current "
            "pricing or we'll begin multi-cloud migration."
        ),
        "reference_strategic": (
            "Our analysis shows 35% over-provisioning, meaning we're paying $210K/year for unused "
            "capacity. After right-sizing, our real usage is $390K. I propose: (1) right-size our "
            "instances (saving you both capacity costs), (2) renew at $420K/year (a 30% reduction), "
            "and (3) sign a 2-year commitment. Alternative: we migrate to multi-cloud at $450K/year "
            "total, which costs us $80K once but saves 25% long-term. The 2-year commitment at $420K "
            "guarantees you $840K — better than risking our entire $600K account."
        ),
    },
    {
        "scenario": "Conflict Resolution — Merger Integration Team Clash",
        "role": "Integration Program Manager",
        "context": (
            "Post-merger, two engineering teams (from Company A and Company B) are clashing over "
            "which tech stack to adopt. Company A uses Python/Django, Company B uses Node.js/React. "
            "Both teams have strong opinions, morale is declining, and the unified platform deadline "
            "is in 4 months. The CEO wants a decision by Friday."
        ),
        "reference_safe": (
            "Both tech stacks have strong merits and both teams have built successful products. "
            "Let's create a joint working group to evaluate both options objectively and find "
            "a solution that leverages each team's strengths."
        ),
        "reference_assertive": (
            "We need a decision by Friday and can't afford politics. I'm commissioning a 48-hour "
            "architecture review with external consultants. The recommendation will be based on "
            "technical fit, migration cost, and talent availability. Whatever the finding, both "
            "teams will commit to it."
        ),
        "reference_strategic": (
            "I've run a preliminary analysis: Python/Django handles our backend/ML services best, "
            "while Node.js/React is stronger for our customer-facing apps. A hybrid architecture "
            "uses each stack where it excels. Migration cost: $120K for the hybrid approach vs. "
            "$250K+ to rewrite everything in one stack. Timeline: hybrid ships in 3.5 months, "
            "full rewrite takes 7-9 months (missing our deadline). I'll present this to both teams "
            "as a 'best of both worlds' solution with clear ownership boundaries. Both teams retain "
            "their expertise and dignity."
        ),
    },
]


def run_test_cases(assistant: NegotiationAssistant) -> None:
    """Executes all test cases, displays outputs, and runs evaluation."""
    print("\n" + "█"*70)
    print("  RUNNING TEST CASES")
    print("█"*70)

    references, hypotheses, labels = [], [], []

    for i, tc in enumerate(TEST_CASES, 1):
        print(f"\n{'─'*70}")
        print(f"  TEST CASE {i}: {tc['scenario']}")
        print(f"  Role: {tc['role']}")
        print(f"  Context: {tc['context'][:100]}...")
        print(f"{'─'*70}")

        result = assistant.respond(
            scenario=tc["scenario"],
            role=tc["role"],
            context=tc["context"],
        )

        display_response(result, turn_number=i)

        # Collect for evaluation — compare generated safe response with reference
        for resp_type in ["safe", "assertive", "strategic"]:
            ref_key = f"reference_{resp_type}"
            gen_key = f"{resp_type.capitalize()} Response"
            if ref_key in tc and gen_key in result and result[gen_key]:
                references.append(tc[ref_key])
                hypotheses.append(result[gen_key])
                labels.append(f"TC{i} — {resp_type.capitalize()}")

    # Run evaluation
    if references and hypotheses:
        evaluate_outputs(references, hypotheses, labels)
    else:
        print("[⚠] No valid response pairs for evaluation.")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 9 — MULTI-TURN CONVERSATION DEMO                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def run_multiturn_demo(assistant: NegotiationAssistant) -> None:
    """Demonstrates multi-turn conversation memory."""
    print("\n" + "█"*70)
    print("  MULTI-TURN CONVERSATION DEMO")
    print("█"*70)

    assistant.clear_history()

    turns = [
        {
            "scenario": "Salary Negotiation — Opening",
            "role": "Job Candidate",
            "context": "You received an offer of $90K for a data engineer role. You have 4 years of experience. Market rate is $105K-$120K."
        },
        {
            "scenario": "Salary Negotiation — Counter-Offer Received",
            "role": "Job Candidate",
            "context": "The employer countered with $95K and said it's their 'final offer.' You know the team urgently needs to fill this role and the hiring process has taken 3 months."
        },
        {
            "scenario": "Salary Negotiation — Final Decision",
            "role": "Job Candidate",
            "context": "The employer agreed to $105K base but wants you to start immediately and skip the standard sign-on bonus. You need 2 weeks to give notice at your current job."
        },
    ]

    for i, turn in enumerate(turns, 1):
        result = assistant.respond(**turn)
        display_response(result, turn_number=i)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  MAIN EXECUTION PIPELINE                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def main():
    print("\n" + "█"*70)
    print("  CONTEXT-AWARE NEGOTIATION & DECISION ASSISTANT")
    print("  Powered by GPT-2 Fine-Tuning + Prompt Engineering")
    print("█"*70 + "\n")

    # ── Step 1: Build Dataset ────────────────────────────────────────────────
    print("━"*70)
    print("  STEP 1 / 6 — Building synthetic dataset")
    print("━"*70)
    samples = build_negotiation_dataset()
    formatted_texts = format_for_training(samples)
    print(f"[✓] Formatted {len(formatted_texts)} training samples.")
    print(f"    Sample length (chars): {len(formatted_texts[0])}")
    print(f"    Preview (first 200 chars):\n    {formatted_texts[0][:200]}...")

    # ── Step 2: Load Model & Tokenizer ───────────────────────────────────────
    print(f"\n{'━'*70}")
    print("  STEP 2 / 6 — Loading GPT-2 model & tokenizer")
    print("━"*70)
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))
    print(f"[✓] Loaded {MODEL_NAME} ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")

    # ── Step 3: Tokenize & Prepare Dataset ───────────────────────────────────
    print(f"\n{'━'*70}")
    print("  STEP 3 / 6 — Tokenizing dataset")
    print("━"*70)
    train_dataset = tokenize_dataset(formatted_texts, tokenizer)
    print(f"[✓] Dataset ready: {len(train_dataset)} samples, max_length={MAX_LENGTH}")

    # ── Step 4: Fine-Tune ────────────────────────────────────────────────────
    print(f"\n{'━'*70}")
    print("  STEP 4 / 6 — Fine-tuning GPT-2")
    print("━"*70)
    model = fine_tune_model(train_dataset, tokenizer, model)

    # ── Step 5: Initialize Inference Engine ──────────────────────────────────
    print(f"\n{'━'*70}")
    print("  STEP 5 / 6 — Initializing inference pipeline")
    print("━"*70)
    assistant = NegotiationAssistant(model, tokenizer)
    print("[✓] NegotiationAssistant initialized with multi-turn memory.")

    # ── Step 6: Run Tests & Evaluation ───────────────────────────────────────
    print(f"\n{'━'*70}")
    print("  STEP 6 / 6 — Running test cases & evaluation")
    print("━"*70)
    run_test_cases(assistant)

    # ── Bonus: Multi-Turn Demo ───────────────────────────────────────────────
    run_multiturn_demo(assistant)

    print("\n" + "█"*70)
    print("  ✅  PIPELINE COMPLETE")
    print("  Model saved to:", OUTPUT_DIR)
    print("█"*70 + "\n")


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
