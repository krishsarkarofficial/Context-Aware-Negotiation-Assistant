# 🤝 Context-Aware Negotiation & Decision Assistant

> A complete end-to-end Generative AI pipeline that fine-tunes **GPT-2** to understand real-world negotiation scenarios and generate **Safe**, **Assertive**, and **Strategic** responses — with best-strategy recommendations and multi-turn conversational memory.

**Author:** Krish Sarkar
**Platform:** Google Colab (GPU recommended)  
**Base Model:** GPT-2 (124M parameters, Hugging Face Transformers)

---

## 📑 Table of Contents

1. [Project Overview](#project-overview)
2. [How It Works — End-to-End Pipeline](#how-it-works--end-to-end-pipeline)
3. [Section-by-Section Breakdown](#section-by-section-breakdown)
4. [Dataset Details](#dataset-details)
5. [Model Architecture & Fine-Tuning](#model-architecture--fine-tuning)
6. [Inference Engine & Multi-Turn Memory](#inference-engine--multi-turn-memory)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Installation & Setup](#installation--setup)
9. [Usage Guide](#usage-guide)
10. [Project Structure](#project-structure)
11. [Technical Decisions & Design Rationale](#technical-decisions--design-rationale)

---

## Project Overview

This project builds a **domain-specific AI negotiation coach** that:

- **Generates three response styles** for any negotiation scenario — Safe (diplomatic), Assertive (firm), and Strategic (data-driven)
- **Recommends the best strategy** with an explanation of why it's optimal
- **Remembers previous turns** so advice stays contextually relevant across a multi-turn negotiation
- **Evaluates its own output quality** using standard NLP metrics (BLEU and ROUGE)

The entire pipeline — from dataset creation to model evaluation — runs in a single Python script (`negotiation_assistant.py`) or the companion Colab notebook (`Context_Aware_Negotiation_Assistant.ipynb`).

---

## How It Works — End-to-End Pipeline

The system executes a **6-step sequential pipeline** when you run `main()`:

```
┌─────────────────────────────────────────────────────────────────┐
│                     EXECUTION PIPELINE                          │
│                                                                 │
│  Step 1  →  Build synthetic dataset (75 scenarios)              │
│  Step 2  →  Load GPT-2 model & tokenizer from Hugging Face     │
│  Step 3  →  Tokenize dataset for causal language modeling       │
│  Step 4  →  Fine-tune GPT-2 with Trainer API                   │
│  Step 5  →  Initialize inference engine with conversation memory│
│  Step 6  →  Run test cases & evaluate with BLEU/ROUGE           │
│  Bonus   →  Multi-turn conversation demo                        │
└─────────────────────────────────────────────────────────────────┘
```

**In plain English:**  
We first create training data that teaches the model what good negotiation responses look like. Then we take a pre-trained GPT-2 model and fine-tune it on this data so it learns the *format* and *reasoning patterns* of negotiation advice. Finally, we wrap the model in an inference engine that lets users describe any negotiation and get structured advice back.

---

## Section-by-Section Breakdown

### Section 1 — Environment Setup

**What it does:** Imports all required libraries, configures GPU/CPU device, sets random seeds for reproducibility, and defines global hyperparameters.

**Key components:**
| Constant | Value | Purpose |
|---|---|---|
| `SEED` | 42 | Reproducibility across all random operations |
| `MODEL_NAME` | `"gpt2"` | Base model from Hugging Face Hub |
| `MAX_LENGTH` | 512 | Maximum token sequence length |
| `TRAIN_EPOCHS` | 3 | Number of fine-tuning passes over the dataset |
| `BATCH_SIZE` | 2 | Samples per training step (small for GPU memory) |
| `LEARNING_RATE` | 5e-5 | AdamW optimizer learning rate |
| `WARMUP_STEPS` | 50 | Linear warmup before full learning rate |
| `GRADIENT_ACCUMULATION` | 4 | Effective batch size = 2 × 4 = 8 |

**Why it matters:** Reproducibility seeds ensure that every run produces the same results. The small batch size + gradient accumulation is a standard technique to train on GPUs with limited memory while maintaining training stability.

---

### Section 2 — Synthetic Dataset Creation

**What it does:** The `build_negotiation_dataset()` function generates **75 hand-crafted negotiation scenarios** spanning 7 domains.

**How the data is structured:**  
Each sample is a dictionary with 7 fields:

```python
{
    "scenario":  "What is being negotiated",
    "role":      "Who the user is playing",
    "context":   "Background details, numbers, leverage points",
    "safe":      "Diplomatic, relationship-preserving response",
    "assertive": "Firm, boundary-setting response",
    "strategic": "Data-driven, creative problem-solving response",
    "best":      "Which strategy is recommended (Safe/Assertive/Strategic)"
}
```

**Domain distribution:**

| Domain | Samples | Examples |
|---|---|---|
| Salary Negotiation | 15 | Initial offer, counter-offer, promotion, equity, relocation |
| Vendor / Procurement | 7 | SaaS renewal, bulk discount, SLAs, payment terms, quality issues |
| Conflict Resolution | 7 | Team disagreements, client complaints, cross-cultural issues |
| Business Partnerships | 3 | Revenue share, joint ventures, white-label agreements |
| Real Estate | 3 | Commercial lease, home purchase, rent renewal |
| Freelance / Consulting | 4 | Rate negotiation, scope creep, late payments, retainers |
| Miscellaneous | 5 | WFH policy, enterprise deals, contract termination, insurance claims |

**Why synthetic data?** Real negotiation transcripts are private and hard to obtain. Synthetic data lets us control diversity, quality, and format consistency — all critical when teaching a small model a specific output structure.

---

### Section 3 — Data Formatting (GPT-2 Training Prompts)

**What it does:** Converts each raw sample dictionary into a formatted text string using a `PROMPT_TEMPLATE`.

**The template structure:**

```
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
Reason: The {best} approach is most effective here because it balances
the need for a favorable outcome with maintaining the relationship
and leveraging available data.
[END]
```

**Why this format matters:** GPT-2 is a *causal language model* — it learns to predict the next token. By formatting every training example with this consistent structure (delimiters like `[NEGOTIATION ASSISTANT]`, `--- RESPONSE OPTIONS ---`, and `[END]`), the model learns:
1. When it sees the prompt prefix, it should generate responses in this specific order
2. The `[END]` token signals where to stop
3. The section headers guide the structure of its output

---

### Section 4 — Model Fine-Tuning

**What it does:** Tokenizes the formatted prompts into numerical sequences and fine-tunes GPT-2 using the Hugging Face `Trainer` API.

#### Tokenization (`tokenize_dataset`)

- Converts text strings → token ID sequences using GPT-2's BPE (Byte Pair Encoding) tokenizer
- Applies **truncation** (cuts at 512 tokens) and **padding** (pads shorter sequences to 512)
- Sets `labels = input_ids` because this is **causal language modeling** (the model predicts each next token given all previous tokens — also called *teacher forcing*)

#### Fine-Tuning (`fine_tune_model`)

Key training configuration:

| Setting | Value | Why |
|---|---|---|
| Epochs | 3 | Enough to learn the format without overfitting on 75 samples |
| Batch size | 2 | Fits in Colab GPU memory (~16GB) |
| Gradient accumulation | 4 | Effective batch = 8, smoother gradient updates |
| Learning rate | 5e-5 | Standard for GPT-2 fine-tuning (not too aggressive) |
| LR scheduler | Cosine | Gradually reduces LR, better convergence than constant |
| Weight decay | 0.01 | L2 regularization to prevent overfitting |
| FP16 | Auto | Uses 16-bit precision on GPU for 2× speedup + lower memory |
| MLM | False | GPT-2 is autoregressive (causal), NOT masked language modeling |

**After training:** The fine-tuned model and tokenizer are saved to `./negotiation_model/`.

---

### Section 5 — Prompt Engineering Layer

**What it does:** Defines the `INFERENCE_PROMPT_TEMPLATE` — the prompt format used at inference time (when the user asks for advice).

**How it differs from the training template:**
- The training template includes all three responses + the recommendation (the model sees the full example)
- The inference template only includes the scenario setup and stops after `Safe Response:` — the model must *generate* everything from that point onward

```
[NEGOTIATION ASSISTANT]
{conversation_history}
Scenario: {scenario}
Role: {role}
Context: {context}

--- RESPONSE OPTIONS ---
Safe Response:
```

The model then continues generating text, filling in the Safe response, the Assertive response, the Strategic response, and the recommendation — because it learned this pattern during fine-tuning.

**Conversation history injection:** If there are previous turns, they're prepended to the prompt as a `--- CONVERSATION HISTORY ---` block, giving the model context about what was already discussed.

---

### Section 6 — Inference Pipeline (NegotiationAssistant Class)

**What it does:** The `NegotiationAssistant` class is the main user-facing interface. It wraps the fine-tuned model in a clean API with conversation memory.

#### Core Methods

**`_generate(prompt)`** — Low-level text generation with carefully tuned sampling:

| Parameter | Value | Effect |
|---|---|---|
| `temperature` | 0.7 | Moderate creativity (1.0 = random, 0.0 = deterministic) |
| `top_k` | 50 | Only considers the top 50 tokens at each step |
| `top_p` | 0.92 | Nucleus sampling — picks from tokens covering 92% probability mass |
| `repetition_penalty` | 1.2 | Discourages repeating the same phrases |
| `no_repeat_ngram_size` | 3 | Prevents repeating any 3-word sequence |
| `max_new_tokens` | 400 | Maximum tokens to generate per response |

**`_post_process(raw_output)`** — Parses the model's free-form text output into a structured dictionary by searching for section headers (`Safe Response:`, `Assertive Response:`, etc.) and extracting text between them. Falls back to raw text if parsing fails.

**`respond(scenario, role, context)`** — The main entry point:
1. Builds a history string from the last 3 turns (sliding window)
2. Constructs the inference prompt
3. Generates text
4. Parses the output into structured responses
5. Stores the turn summary in memory for future turns

**`clear_history()`** — Resets the conversation memory.

**`display_response(result)`** — Pretty-prints the structured output with emoji formatting.

#### Multi-Turn Memory System

The assistant maintains a `conversation_history` list. Each turn stores:
```
"Scenario: <scenario> | Role: <role> | Recommended: <strategy>"
```

On subsequent turns, the **last 3 entries** are injected into the prompt as context. This enables the model to:
- Reference earlier advice
- Maintain consistency across a multi-round negotiation
- Adapt recommendations based on how the negotiation has progressed

---

### Section 7 — Evaluation Metrics (BLEU + ROUGE)

**What it does:** Measures how closely the model's generated responses match human-written reference responses.

#### BLEU Score (`compute_bleu`)
- **What it measures:** Precision of n-gram overlaps (how many word sequences in the generated text also appear in the reference)
- **Range:** 0.0 (no overlap) to 1.0 (perfect match)
- **Uses:** Sentence-level BLEU with Method 1 smoothing (handles short sentences gracefully)
- **Tokenization:** NLTK `word_tokenize` on lowercased text

#### ROUGE Scores (`compute_rouge`)
- **ROUGE-1:** Unigram (single word) overlap — measures vocabulary similarity
- **ROUGE-2:** Bigram (2-word) overlap — measures phrase-level similarity
- **ROUGE-L:** Longest Common Subsequence — measures overall structural similarity
- **All report F1 scores** (harmonic mean of precision and recall)

#### Aggregate Evaluation (`evaluate_outputs`)
- Runs both metrics on all test case response pairs
- Reports per-sample scores and averages
- Compares generated Safe, Assertive, and Strategic responses against hand-written references

**Why both metrics?** BLEU focuses on *precision* (are the generated words correct?), ROUGE on *recall* (did we capture the key information?). Together they give a balanced view of output quality.

---

### Section 8 — Test Cases

**What it does:** Defines **3 detailed test scenarios** with reference responses (ground truth) for each of the three styles:

1. **Salary Negotiation** — Senior Data Scientist role ($140K offer vs. $165K-$190K market)
2. **Vendor Negotiation** — Cloud infrastructure renewal with 18% price increase
3. **Conflict Resolution** — Post-merger tech stack clash (Python/Django vs. Node.js/React)

Each test case includes `reference_safe`, `reference_assertive`, and `reference_strategic` — the "gold standard" responses the model is evaluated against. The `run_test_cases()` function:
1. Feeds each scenario to the assistant
2. Displays the generated responses
3. Collects all reference/generated pairs and runs BLEU + ROUGE evaluation

---

### Section 9 — Multi-Turn Conversation Demo

**What it does:** Demonstrates the conversation memory feature with a **3-turn salary negotiation** that progresses naturally:

1. **Turn 1 — Opening:** Received $90K offer, market rate is $105K-$120K
2. **Turn 2 — Counter-Offer:** Employer says $95K is "final," but they urgently need to fill the role
3. **Turn 3 — Final Decision:** Agreed to $105K but wants immediate start, no sign-on bonus

Each turn builds on the previous, and the model can reference earlier context in its recommendations — showing that the memory system works.

---

## Dataset Details

### Response Style Definitions

| Style | Tone | When to Use | Example Trait |
|---|---|---|---|
| **Safe** | Diplomatic, gentle | When preserving the relationship is the top priority | "Would it be possible to discuss..." |
| **Assertive** | Firm, direct | When boundaries must be set clearly | "I need at least X and I'm firm on that." |
| **Strategic** | Data-driven, creative | When you have leverage and want to maximize value | "Data shows X. I propose Y, which benefits us both because Z." |

### Best Strategy Distribution

In most scenarios (roughly 85%), **Strategic** is the recommended approach because it produces the highest-value outcomes while preserving relationships. Exceptions:
- **Assertive** is recommended when simplicity and directness are more effective (e.g., 50/50 JV ownership, insurance claims)
- **Safe** is recommended when empathy is critical (e.g., employee underperformance where personal issues may be involved)

---

## Model Architecture & Fine-Tuning

```
┌──────────────────────────────────────────────┐
│              GPT-2 (124M params)             │
│                                              │
│  12 Transformer decoder layers               │
│  768 hidden dimensions                       │
│  12 attention heads                          │
│  50,257 vocab size (BPE tokenizer)           │
│                                              │
│  Pre-trained on: WebText (8M web pages)      │
│  Fine-tuned on: 75 negotiation scenarios     │
│  Fine-tuning task: Causal Language Modeling   │
└──────────────────────────────────────────────┘
```

**What fine-tuning does:** The model already "knows" English from pre-training. Fine-tuning teaches it:
- The specific prompt/response structure (`[NEGOTIATION ASSISTANT]` ... `[END]`)
- The three-tier response format (Safe → Assertive → Strategic)
- Domain-specific vocabulary and reasoning patterns for negotiations
- How to make strategy recommendations

---

## Inference Engine & Multi-Turn Memory

```
         User Input
              │
              ▼
  ┌───────────────────────┐
  │  Build Prompt          │ ← Inject conversation history (last 3 turns)
  │  (Section 5 template)  │
  └──────────┬────────────┘
              │
              ▼
  ┌───────────────────────┐
  │  Generate Text         │ ← GPT-2 with sampling (temp=0.7, top_p=0.92)
  │  (max 400 new tokens)  │
  └──────────┬────────────┘
              │
              ▼
  ┌───────────────────────┐
  │  Post-Process          │ ← Parse into {Safe, Assertive, Strategic, Recommendation}
  │  (Section delimiter    │
  │   extraction)          │
  └──────────┬────────────┘
              │
              ▼
  ┌───────────────────────┐
  │  Store Turn in Memory  │ ← Append scenario + recommendation to history list
  └──────────┬────────────┘
              │
              ▼
       Structured Output
```

---

## Evaluation Metrics

The pipeline automatically evaluates generated responses against hand-written references:

| Metric | What It Measures | Ideal Range |
|---|---|---|
| BLEU | Precision of n-gram matches | 0.3–0.7 for fine-tuned models |
| ROUGE-1 | Word-level recall | 0.4–0.8 |
| ROUGE-2 | Phrase-level recall | 0.2–0.5 |
| ROUGE-L | Structural similarity (longest common subsequence) | 0.3–0.7 |

> **Note:** Scores below these ranges are expected for a small model (124M params) fine-tuned on only 75 examples. The primary goal is learning the *output structure*, not matching reference wording perfectly.

---

## Installation & Setup

### Google Colab (Recommended)

1. Upload or open `Context_Aware_Negotiation_Assistant.ipynb` in Google Colab
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Run all cells — the notebook handles installation automatically

### Local Environment

```bash
# 1. Clone / download the project
cd "AI project"

# 2. Install dependencies
pip install transformers datasets accelerate evaluate rouge-score nltk torch

# 3. Run the pipeline
python negotiation_assistant.py
```

### Requirements

| Package | Min Version | Purpose |
|---|---|---|
| `torch` | 2.0+ | Deep learning framework |
| `transformers` | 4.30+ | GPT-2 model, tokenizer, Trainer API |
| `datasets` | 2.0+ | Hugging Face dataset handling |
| `accelerate` | 0.20+ | Training acceleration |
| `evaluate` | 0.4+ | Metrics computation |
| `rouge-score` | 0.1+ | ROUGE evaluation |
| `nltk` | 3.8+ | Tokenization for BLEU |
| `numpy` | 1.24+ | Numerical operations |

---

## Usage Guide

### Running the Full Pipeline

```python
python negotiation_assistant.py
```

This runs all 6 steps sequentially: dataset → tokenization → fine-tuning → inference → testing → evaluation.

### Using the Assistant Programmatically

```python
# After fine-tuning, you can use the assistant directly:
assistant = NegotiationAssistant(model, tokenizer)

result = assistant.respond(
    scenario="Salary Negotiation",
    role="Job Candidate",
    context="Offered $90K, market rate is $110K, 5 years experience."
)

# result is a dict with keys:
# "Safe Response", "Assertive Response", "Strategic Response",
# "Recommended Strategy", "Reason"

display_response(result, turn_number=1)
```

### Multi-Turn Usage

```python
# Turn 1
result1 = assistant.respond(
    scenario="Opening Offer",
    role="Candidate",
    context="Received $85K offer..."
)

# Turn 2 — the assistant remembers Turn 1
result2 = assistant.respond(
    scenario="Counter-Offer",
    role="Candidate",
    context="Employer countered with $90K..."
)

# Reset memory when starting a new negotiation
assistant.clear_history()
```

---

## Project Structure

```
AI project/
├── negotiation_assistant.py              # Complete pipeline (1,050 lines)
│   ├── Section 1: Environment Setup      # Imports, GPU config, constants
│   ├── Section 2: Dataset Creation       # 75 synthetic negotiation samples
│   ├── Section 3: Data Formatting        # Prompt template for training
│   ├── Section 4: Model Fine-Tuning      # Tokenization + HF Trainer
│   ├── Section 5: Prompt Engineering     # Inference prompt template
│   ├── Section 6: Inference Pipeline     # NegotiationAssistant class
│   ├── Section 7: Evaluation Metrics     # BLEU + ROUGE computation
│   ├── Section 8: Test Cases             # 3 test scenarios with references
│   └── Section 9: Multi-Turn Demo        # 3-turn conversation example
│
├── Context_Aware_Negotiation_Assistant.ipynb  # Colab notebook version
│
├── README.md                             # ← This documentation
│
└── negotiation_model/                    # (Created after training)
    ├── config.json                       # Model architecture config
    ├── pytorch_model.bin                 # Fine-tuned weights
    ├── tokenizer.json                    # Tokenizer vocabulary
    └── ...
```

---

## Technical Decisions & Design Rationale

### Why GPT-2 instead of a larger model?

- **Colab-friendly:** GPT-2 (124M params) fits in a free-tier T4 GPU (16GB VRAM). Larger models like GPT-2 Medium (355M) or LLaMA would require more memory or quantization.
- **Fast iteration:** Fine-tuning takes ~5–10 minutes on a T4, enabling rapid experimentation.
- **Educational clarity:** The pipeline demonstrates fine-tuning fundamentals without infrastructure complexity.

### Why synthetic data?

- Real negotiation transcripts are confidential and scarce
- Synthetic data ensures consistent format across all 75 samples
- The three-style response format (Safe/Assertive/Strategic) is a novel structure that doesn't exist in public datasets
- Quality control: every sample is reviewed for realism and diversity

### Why causal LM (not classification)?

- The task is *generative* — we need the model to write novel responses, not pick from a fixed set
- Causal LM (predicting the next token) naturally handles open-ended text generation
- The structured prompt template constrains the output format without limiting creativity in the responses themselves

### Why cosine learning rate scheduling?

- Standard linear decay can be too aggressive for small datasets
- Cosine scheduling keeps the learning rate higher for longer, allowing the model more time to learn the negotiation patterns before cooling down
- Combined with warmup (50 steps), this prevents early instability

### Why a sliding window of 3 turns for memory?

- GPT-2's context window is 1024 tokens — storing too much history would leave no room for the current scenario and generated response
- 3 turns captures the most recent negotiation dynamic without exceeding token limits
- Older turns become less relevant as negotiations evolve

---

> **Built with ❤️ by Krish Sarkar** — Context-Aware Negotiation & Decision Assistant using Generative AI
