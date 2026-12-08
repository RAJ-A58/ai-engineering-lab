# AI Engineering Lab

Hands-on code, experiments, evaluations, and projects across the AI engineering stack.

## Repository Structure

| Topic | Folder | Focus |
| :--- | :--- | :--- |
| Orientation & Tooling | `orientation-tooling/` | Python, Pydantic, Async IO, Git, `uv`, Docker, FastAPI, LLM APIs |
| Math, Stats & ML Foundations | `math-stats-ml/` | Probability, Stats, Regression, Backprop from scratch, PyTorch, Seq2Seq |
| How LLMs Work | `how-llms-work/` | Tokenization, Attention, Transformers, GPT from scratch, SFT/RLHF |
| Building with LLM APIs | `building-with-llm-apis/` | Prompting, DSPy, Structured Outputs, Tool Calling, Streaming, Caching |
| Embeddings, Retrieval & RAG | `embeddings-rag/` | Embeddings, Vector DBs, Chunking, Hybrid Search, Rerankers, RAGAS |
| AI Agents | `ai-agents/` | Agent Loops, Tools, MCP Servers, Memory, LangGraph, Multi-Agent, A2A |
| Evals & Observability | `evals-observability/` | Error Analysis, LLM-as-a-Judge, promptfoo, DeepEval, Langfuse, Phoenix |
| Safety, Security & Guardrails | `safety-security-guardrails/` | Prompt Injection, Threat Modeling, Guardrails, Fallbacks |
| Fine-tuning & Model Adaptation | `fine-tuning-adaptation/` | LoRA, QLoRA, Unsloth, TRL, DPO, Quantization |
| Inference, Serving & LLMOps | `inference-serving-llmops/` | KV Cache, Ollama, vLLM, Docker, Kubernetes, LiteLLM Gateways |
| System Design & Capstone | `system-design-capstone/` | AI System Design & Final Capstone |

## Setup

This repo uses [`uv`](https://docs.astral.sh/uv/) for Python environment and dependency management.

```bash
# Clone the repository
git clone https://github.com/RAJ-A58/ai-engineering-lab.git
cd ai-engineering-lab

# Navigate to a project and sync dependencies
uv sync
```

> **Note:** Never commit `.env` files or API keys. Copy `.env.example` to `.env` locally when running LLM API examples.

## Topics Checklist

- [ ] Orientation & Tooling
- [ ] Math, Stats & ML Foundations
- [ ] How LLMs Work
- [ ] Building with LLM APIs
- [ ] Embeddings, Retrieval & RAG
- [ ] AI Agents
- [ ] Evals & Observability
- [ ] Safety, Security & Guardrails
- [ ] Fine-tuning & Model Adaptation
- [ ] Inference, Serving & LLMOps
- [ ] System Design & Capstone
