# 100 Days of AI Engineering

Hands-on code, experiments, evaluations, and projects built while following the **100 Days of AI Engineering** curriculum.

## Repository Structure

| Phase | Days | Folder | Focus |
| :--- | :---: | :--- | :--- |
| 1 | 1–7 | `01-orientation-tooling/` | Python, Pydantic, Async IO, Git, `uv`, Docker, FastAPI, LLM APIs |
| 2 | 8–18 | `02-math-stats-ml/` | Probability, Stats, Regression, Backprop from scratch, PyTorch, Seq2Seq |
| 3 | 19–31 | `03-how-llms-work/` | Tokenization, Attention, Transformers, GPT from scratch, SFT/RLHF |
| 4 | 32–40 | `04-building-with-llm-apis/` | Prompting, DSPy, Structured Outputs, Tool Calling, Streaming, Caching |
| 5 | 41–52 | `05-embeddings-rag/` | Embeddings, Vector DBs, Chunking, Hybrid Search, Rerankers, RAGAS |
| 6 | 53–69 | `06-ai-agents/` | Agent Loops, Tools, MCP Servers, Memory, LangGraph, Multi-Agent, A2A |
| 7 | 70–78 | `07-evals-observability/` | Error Analysis, LLM-as-a-Judge, promptfoo, DeepEval, Langfuse, Phoenix |
| 8 | 79–84 | `08-safety-security-guardrails/` | Prompt Injection, Threat Modeling, Guardrails, Fallbacks |
| 9 | 85–89 | `09-fine-tuning-adaptation/` | LoRA, QLoRA, Unsloth, TRL, DPO, Quantization |
| 10 | 90–98 | `10-inference-serving-llmops/` | KV Cache, Ollama, vLLM, Docker, Kubernetes, LiteLLM Gateways |
| 11 | 99–100 | `11-system-design-capstone/` | AI System Design & Final Capstone |

## Setup

This repo uses [`uv`](https://docs.astral.sh/uv/) for Python environment and dependency management.

```bash
# Clone the repository
git clone <your-repo-url>
cd <repo-name>

# Navigate to a phase/project and sync dependencies
uv sync
```

> **Note:** Never commit `.env` files or API keys. Copy `.env.example` to `.env` locally when running LLM API examples.

## Progress Log

- [ ] **Phase 1:** Orientation & Tooling (Days 1–7)
- [ ] **Phase 2:** Math, Stats & ML Foundations (Days 8–18)
- [ ] **Phase 3:** How LLMs Work (Days 19–31)
- [ ] **Phase 4:** Building with LLM APIs (Days 32–40)
- [ ] **Phase 5:** Embeddings, Retrieval & RAG (Days 41–52)
- [ ] **Phase 6:** AI Agents (Days 53–69)
- [ ] **Phase 7:** Evals & Observability (Days 70–78)
- [ ] **Phase 8:** Safety, Security & Guardrails (Days 79–84)
- [ ] **Phase 9:** Fine-tuning & Model Adaptation (Days 85–89)
- [ ] **Phase 10:** Inference, Serving & LLMOps (Days 90–98)
- [ ] **Phase 11:** System Design & Capstone (Days 99–100)
