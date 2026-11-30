# VoiceShield AI

**Real-time AI-powered voice cloning detection system.**

Detects whether a voice sample is **genuine human speech** or **AI-cloned/synthetic** using spectral analysis and an agentic AI investigation pipeline.

**Live Demo:** [voiceshieldai.streamlit.app](https://voiceshieldai-ltojakcxf5vnb8mz4k2r6y.streamlit.app)

---

## Project Structure

| File | Purpose |
|------|---------|
| pp.py | Main Streamlit web application. Handles UI (glassmorphism styling), audio input (mic recording / file upload), orchestrates the classifier and AI agent, and displays results. |
| udio_classifier.py | Extracts 4 spectral features from audio using FFT — Zero-Crossing Rate (ZCR), Spectral Centroid, High-Frequency Ratio (>5 kHz), and Spectral Flatness — then scores them against thresholds to classify audio as genuine or synthetic. |
| gent.py | Implements a 3-step ReAct (Reasoning + Acting) agent that performs a structured forensic investigation: Step 1 (Observe) retrieves knowledge via RAG, Step 2 (Reason) analyzes features, Step 3 (Conclude) gives a final verdict with explanation. |
| 
ag_engine.py | Retrieval-Augmented Generation (RAG) engine. Uses TF-IDF vectorization and cosine similarity to search the knowledge base and retrieve the most relevant context for the agent. |
| ollama_client.py | LLM client that connects to a local Ollama instance for language model inference. Falls back to a built-in expert engine if Ollama is not running. |
| safety.py | Safety guardrails module. Detects prompt injection attacks using keyword filtering and pattern matching to prevent adversarial manipulation of the AI agent. |
| knowledge.txt | Curated knowledge base (8 paragraphs) covering voice cloning techniques, detection methods, spectral analysis, and voice security research. Used by the RAG engine. |
| 
equirements.txt | Python dependencies: streamlit, soundfile, 
umpy, scikit-learn. |

---

## How It Works

`
Audio Input (mic/upload)
        |
        v
  Audio Classifier (FFT -> 4 spectral features -> score)
        |
        v
  ReAct Agent (3-step investigation)
    Step 1: RAG retrieves relevant knowledge
    Step 2: Reasons over features + knowledge
    Step 3: Concludes with verdict + explanation
        |
        v
  Result: CLONED or NOT CLONED (with confidence %)
`

---

## Tech Stack

- **Frontend:** Streamlit (Python web framework)
- **Audio Processing:** NumPy, FFT-based spectral analysis
- **RAG Engine:** scikit-learn (TF-IDF + Cosine Similarity)
- **LLM:** Ollama (local) with built-in fallback
- **Deployment:** Streamlit Community Cloud

---

## Run Locally

`ash
pip install -r requirements.txt
streamlit run app.py
`

---

Built by [Anandita](https://github.com/Ananditaishere)
