# 🎙️ Real-Time Voice Customer Support Agent

A real-time, voice-first customer support agent for **Phones company**, a fictional telecom company. Callers speak to the assistant over a live audio session. It can check account balances, answer plan and billing questions from PDF documentation using retrieval-augmented generation (RAG), report 4G/5G network coverage, recommend plans, and escalate to a human with a support ticket.

Built with **LiveKit Agents**, **LangChain**, **Groq**, **Deepgram**, **Inworld TTS**, **Docling** and **Qdrant**.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Codebase](#codebase)
- [Getting Started](#getting-started)
- [Results & Example Conversations](#results--example-conversations)
- [Design Decisions](#design-decisions)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Overview

Telecom support lines handle the same requests all day: *"What's my balance?"*, *"Which plan suits me?"*, *"Is 5G available in my city?"*. This project automates those calls with a voice agent that:

- **Listens** to the caller with multilingual speech-to-text.
- **Decides** what to do with a tool-calling LangChain agent.
- **Answers** from trusted sources: structured account and plan data, or RAG over the company's PDF documents.
- **Speaks** a short, natural reply back with text-to-speech.

Voice interfaces have constraints that text chatbots don't: the agent must detect when the caller has finished speaking, reply quickly, keep answers short enough to listen to, and never read out raw data or tables. The project is designed around those constraints.

---

## Key Features

- 🎙️ **Real-time voice conversation** over LiveKit, with turn detection and automatic greeting.
- 🌍 **Multilingual speech recognition** with Deepgram Nova-3.
- 🧠 **Tool-calling agent** (LangChain + Groq) with six support tools.
- 📚 **RAG over PDF documentation** parsed with Docling and stored in Qdrant.
- 🧩 **Structure-aware chunking**: each chunk keeps its heading path for context.
- 🔇 **Speech-only output filter**: tool results are never read aloud.
- 🛡️ **Prompt-level guardrails**: no invented prices or plans, phone-number validation, and escalation when unsure.
- 🎫 **Human escalation** with a generated support-ticket reference.

---

## System Architecture

```mermaid
graph LR
    CALLER([Caller speaks])

    subgraph VOICE [LiveKit Agent Session]
        STT[Speech-to-Text<br/>Deepgram Nova-3]
        TD{Turn detector<br/>0.5 - 6 s endpointing}
        TTS[Text-to-Speech<br/>Inworld TTS]
    end

    subgraph AGENT [LangChain Tool-Calling Agent]
        LLM[Groq LLM<br/>GPT-OSS 120B]
        FILTER[Speech-only filter]
    end

    subgraph TOOLS [Agent Tools]
        T1[search_plans - RAG]
        T2[check_account_balance]
        T3[check_network_status]
        T4[get_plan_recommendation]
        T5[get_plan_details]
        T6[escalate_to_support]
    end

    subgraph KB [Knowledge Base]
        QD[(Qdrant<br/>cosine, top 5)]
        DB[(Account, plan &<br/>coverage data)]
    end

    subgraph INGEST [Offline Ingestion]
        PDF[3 PDFs]
        DOC[Docling parser<br/>hierarchical chunks]
        EMB[Sentence Transformers<br/>all-MiniLM-L6-v2]
    end

    CALLER --> STT --> TD --> LLM
    LLM --> FILTER --> TTS -->|spoken reply| CALLER
    LLM <-->|tool calls| TOOLS
    T1 --> QD
    T2 & T3 & T4 & T5 --> DB
    PDF --> DOC --> EMB --> QD
```

---

## How It Works

### 1. Document ingestion (offline)

`ingest.py` builds the knowledge base from the PDFs in `docs/`:

1. **Parse** each PDF with Docling, which understands headings, sections and tables.
2. **Chunk** with Docling's `HierarchicalChunker` (up to 500 characters per chunk).
3. **Add context** by prepending the heading path to each chunk, e.g. `Plans > Premium 2GB > Benefits`.
4. **Embed** locally with Sentence Transformers (`all-MiniLM-L6-v2`).
5. **Index** the vectors and metadata in an embedded Qdrant collection (cosine similarity).

### 2. Retrieval-augmented answers

When a caller asks about plans or billing, the `search_plans` tool embeds the question, retrieves the top 5 chunks from Qdrant and passes them to the LLM as numbered sources. The prompt requires the model to:

- answer **only** from the retrieved context,
- say so when information is missing,
- cite the plan name or section,
- format prices in ₹ with their validity period, and
- keep the reply to **one or two sentences** for voice.

### 3. Tool-calling support agent

The LangChain agent (Groq, temperature 0) chooses between six tools:

| Tool | Purpose |
|---|---|
| `search_plans` | RAG search over the plan, billing and coverage documents |
| `check_account_balance` | Balance, bill date, and data/voice/SMS usage for a validated 10-digit number |
| `check_network_status` | 4G/5G availability and coverage by city |
| `get_plan_recommendation` | Suggests a plan from the caller's usage pattern |
| `get_plan_details` | Exact details of a named plan |
| `escalate_to_support` | Creates a support ticket and hands over to a human |

Account, plan and coverage data come from mock datasets that stand in for the operator's real billing and network systems.

### 4. Real-time voice loop

`voice_agent/main.py` connects the agent to a LiveKit `AgentSession`:

- **Speech-to-text:** Deepgram Nova-3 (multilingual)
- **Turn detection:** LiveKit turn detector with fixed endpointing between 0.5 and 6 seconds
- **Text-to-speech:** Inworld TTS
- **Greeting:** the agent introduces itself as soon as the session starts

The agent graph is wrapped in a small **`SpeechOnlyGraph`** filter that removes tool messages from the response stream, so the caller only hears the agent's final conversational answer and never raw tool output.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Voice framework | LiveKit Agents |
| Speech-to-text | Deepgram Nova-3 |
| Text-to-speech | Inworld TTS |
| Agent framework | LangChain (`create_agent`) |
| LLM | Groq (`openai/gpt-oss-120b`) |
| Document parsing | Docling |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | Qdrant (embedded, on disk) |
| Configuration | pydantic-settings + `.env` |
| Language | Python 3.12 |

---

## Codebase

```text
.
├── config.py                  # Central settings (LiveKit, Groq, models, paths) via pydantic-settings
├── ingest.py                  # PDF → Docling → hierarchical chunks → embeddings → Qdrant
├── docs/                      # Knowledge-base documents
│   ├── lauki-plans.pdf
│   ├── lauki-billing-faq.pdf
│   └── lauki-network-coverage.pdf
├── langchain_agent/
│   ├── __init__.py            # Exposes the compiled support agent
│   ├── rag.py                 # Retrieval, context building, and a standalone RAG CLI
│   └── tools.py               # Six agent tools, mock data, system prompt, agent construction
├── voice_agent/
│   ├── __init__.py
│   └── main.py                # LiveKit session: STT, turn detection, TTS, speech-only filter
├── pyproject.toml             # Dependencies
├── .env.example               # Environment variable template
└── README.md
```

| File | What to look at |
|---|---|
| `ingest.py` | How heading paths are prepended to chunks before embedding |
| `langchain_agent/rag.py` | Voice-oriented RAG prompt and source formatting |
| `langchain_agent/tools.py` | Tool definitions, input validation and guardrail rules in the system prompt |
| `voice_agent/main.py` | `SpeechOnlyGraph`, which keeps tool output out of the spoken reply |

---

## Getting Started

### Prerequisites

- Python **3.12+**
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A [LiveKit Cloud](https://livekit.io/) project (URL, API key, API secret)
- A [Groq](https://console.groq.com/keys) API key

### 1. Install dependencies

```bash
uv sync            # or: pip install -e .
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

```env
LIVEKIT_URL=wss://your-project-id.livekit.cloud
LIVEKIT_API_KEY=your_livekit_api_key
LIVEKIT_API_SECRET=your_livekit_api_secret

GROQ_API_KEY=your_groq_api_key
```

Never commit your `.env` file.

### 3. Build the knowledge base

```bash
python ingest.py
```

This parses the PDFs in `docs/`, creates the embeddings and stores them in `./data/qdrant`.

### 4. (Optional) Test RAG on its own

```bash
python -m langchain_agent.rag "What does the Premium plan include?"
```

### 5. Start the voice agent

```bash
python -m voice_agent.main console
```

`console` mode lets you talk to the agent directly from your terminal using your microphone and speakers.

---

## Results & Example Conversations

The agent handles the core support flows end to end by voice:

| Caller says | What the agent does |
|---|---|
| *"What plans do you offer?"* | Searches the plan documentation with RAG and summarises the options in a sentence or two. |
| *"What's my balance? My number is 9876543210."* | Validates the number, looks up the account, and reads back the balance, bill date and remaining data. |
| *"What's the 5G coverage in Bangalore?"* | Reports 4G quality, 5G availability and overall coverage for the city. |
| *"I stream a lot of video. Which plan should I take?"* | Treats this as heavy usage and recommends a higher-data plan with its price and benefits. |
| *"I want to speak to a human."* | Creates a support ticket and gives the caller a reference number and callback time. |

**Behaviour highlights**

- Replies stay short and conversational, with no tables or lists spoken aloud.
- Prices are quoted in ₹ with their validity period, taken from the documentation rather than invented.
- Invalid phone numbers are rejected before any account lookup.
- Requests the agent cannot resolve are escalated instead of guessed.

---

## Design Decisions

- **Tools for facts, RAG for documentation:** account balances and coverage are read exactly from structured data; open questions about plans and billing go to retrieval.
- **Structure-aware chunking:** heading paths keep small chunks meaningful when they are retrieved on their own.
- **Replies designed for listening:** one or two sentences, no formatting, which suits a phone call.
- **A filter between the agent and the speaker:** tool output is useful to the model but should never be read aloud.
- **Local embeddings and vector store:** no per-query embedding cost and no extra network hop in a latency-sensitive loop.
- **Escalation as a tool:** knowing when to hand over makes the assistant safer and more trustworthy.

---

## Future Improvements

- Connect the tools to real billing and network APIs in place of the mock datasets.
- Add caller authentication (for example OTP) before account lookups.
- Add telephony (SIP) so the agent can answer real phone calls.
- Measure latency per stage (STT, LLM, TTS) and track it over time.
- Build an evaluation set for retrieval and answer quality.
- Persist escalation tickets in a database and notify the support team.

---

## Author

**Md. Shahanur Zilane**, Machine Learning & AI Engineer

- GitHub: [ZilanAlvi](https://github.com/ZilanAlvi)
- LinkedIn: [zilane](https://www.linkedin.com/in/zilane)

If you find this project useful, consider giving it a ⭐.
