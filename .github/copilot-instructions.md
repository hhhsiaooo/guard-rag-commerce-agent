# Enterprise AI Commerce Agent - GitHub Copilot Development Instructions

## 1. Project Architecture Overview

This project is an enterprise-grade AI Commerce Agent built with a 3-tier modular pipeline:

- **Tier 1: Intent Router (`src/classifier.py`)**: Hybrid intent classification combining Regex/Static pattern matching and LLM-based fallback.
- **Tier 2: Safety & Compliance Guardrail (`src/guardrail.py`)**: Dual-layer protection using static rule checks (PII, competitor masking, high-risk concepts) and LLM semantic judgment.
- **Tier 3: RAG Engine (`src/rag_engine.py`)**: Vector store retrieval via ChromaDB paired with Google Gemini API for personalized product recommendations.
- **Frontend Dashboard (`app.py`)**: Interactive Streamlit interface tracking multi-turn context, execution metrics, and pipeline debug status.

## 2. Core Development Rules & Guidelines

### A. High Availability & Graceful Degradation (Mandatory)

- **API Exception Handling**: All LLM calls (e.g., Google Gemini API) MUST be wrapped inside `try-except` blocks.
- **Rate Limit / Quota Fallback**:
  - In `Guardrail`: If LLM fails or hits API limits (`RESOURCE_EXHAUSTED`), gracefully fallback to Tier 1 static regex/keyword checks without throwing exceptions.
  - In `RAG Engine`: If Gemini API fails, directly format and return retrieved raw ChromaDB context to the user. Never let the Streamlit UI crash.

### B. Security & Compliance

- **Zero Hardcoded Secrets**: Never hardcode API keys or secrets in source code. Access keys exclusively via `os.getenv("GEMINI_API_KEY")`.
- **Data Privacy**: Ensure PII protection patterns (Taiwan Phone `09xxxxxxxx`, ID card patterns) are strictly enforced in the static guardrail phase.

### C. Technical Stack & Code Style

- **SDK Standard**: Use the official modern Google GenAI SDK (`from google import genai`) and default to model `gemini-3.6-flash`.
- **Type Annotations & Documentation**: All public methods must include Python Type Hints (`from typing import Tuple, Dict, List`) and clear docstrings.
- **Language Standard**: All system prompts, UI elements, user-facing error messages, and LLM output directives must use **Traditional Chinese (繁體中文)**.
