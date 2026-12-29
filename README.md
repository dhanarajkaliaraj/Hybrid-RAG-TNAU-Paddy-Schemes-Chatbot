# 🌾 TNAU Paddy Schemes Chatbot (Hybrid RAG)

An interactive GenAI chatbot built with **Streamlit** that answers questions about Tamil Nadu paddy schemes, subsidies, eligibility rules, and implementing officials from the [TNAU Agritech Portal](https://agritech.tnau.ac.in/expert_system/paddy/Index.html).

It uses a **Hybrid RAG** architecture combining:
- **Dense Vector Search:** FAISS (`text-embedding-3-small`)
- **Sparse Keyword Search:** BM25 with Reciprocal Rank Fusion (RRF)
- **Local Reranking:** Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`) running offline via `sentence-transformers`
- **Knowledge Graph:** Neo4j AuraDB (`LLMGraphTransformer` + ranked Cypher retrieval)
- **Interactive UI:** Streamlit with retrieval toggles, a Source Inspector, and a draggable **Pyvis** Knowledge Graph Explorer

---

## 📁 Project Structure

```text
tnau-hybrid-rag/
├── pipeline/                      # One-time scraping & ingestion scripts
│   ├── scraper.py                 # Scrapes TNAU portal -> data/tnau_paddy_schemes.md
│   └── ingest.py                  # Builds FAISS index & populates Neo4j KG
│
├── data/                          # Raw/cleaned scraped data
│   └── tnau_paddy_schemes.md      # Output from scraper.py
│
├── faiss_tnau_index/              # Pre-built FAISS vector store (copied into Docker)
│   ├── index.faiss
│   └── index.pkl
│
├── app.py                         # Streamlit UI (chat, toggles, source inspector)
├── hybrid_rag.py                  # HybridRAGPipeline (FAISS + BM25 + Rerank + Neo4j)
├── graph_viz.py                   # Pyvis interactive Neo4j graph helper
│
├── .env                           # Local secrets (do not commit to Git)
├── .gitignore
├── .dockerignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## ⚙️ Prerequisites

- **Python 3.12+**
- **OpenAI API Key** (for `gpt-4o-mini` and `text-embedding-3-small`)
- **Neo4j AuraDB** instance (free tier works) or a local Neo4j database
- **Docker Desktop** *(optional, for containerized runs)*

---

## 🔐 Environment Setup

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your_openai_api_key_here

NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

# Recommended after first run to load the cached Cross-Encoder offline
HF_HUB_OFFLINE=1
HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

> **Note:** On your very first local run, comment out `HF_HUB_OFFLINE=1` so `sentence-transformers` can download `cross-encoder/ms-marco-MiniLM-L6-v2` (~91 MB `safetensors` weights). Once cached, uncomment it for faster, offline startup without Hugging Face warnings.

---

## 💻 Option 1: Run Locally

### 1. Create and activate a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Data Pipeline *(one-time or when updating TNAU data)*
```bash
python pipeline/scraper.py
python pipeline/ingest.py
```
This creates `data/tnau_paddy_schemes.md`, builds the local `faiss_tnau_index/`, and populates your Neo4j AuraDB Knowledge Graph.

*(Optional quick CLI test before launching the UI:)*
```bash
python hybrid_rag.py
```

### 4. Start the Streamlit Chatbot
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

---

## 🐳 Option 2: Run with Docker

> **Note:** The Docker container does **not** scrape the web on startup. It copies your pre-built `faiss_tnau_index/` into the image and connects to Neo4j AuraDB at runtime via `.env`. Make sure you have run `pipeline/scraper.py` and `pipeline/ingest.py` locally first.

### 1. Build the Docker image
```bash
docker build -t tnau-hybrid-rag .
```

### 2. Run the container
```bash
docker run -d --name tnau-chatbot -p 8501:8501 --env-file .env tnau-hybrid-rag
```
Open **http://localhost:8501** in your browser.

### 3. Useful Docker commands
```bash
docker logs -f tnau-chatbot      # View live logs
docker stop tnau-chatbot         # Stop the container
docker rm -f tnau-chatbot        # Remove container (before rebuilding)
```

---

## 🔄 Refreshing Data Later

Whenever TNAU updates its paddy schemes:
1. Re-run the local pipeline:
   ```bash
   python pipeline/scraper.py
   python pipeline/ingest.py
   ```
2. Restart Streamlit locally—or rebuild and re-run the Docker container:
   ```bash
   docker build -t tnau-hybrid-rag .
   docker rm -f tnau-chatbot && docker run -d --name tnau-chatbot -p 8501:8501 --env-file .env tnau-hybrid-rag
   ```

---

## 🎛️ App Features

- **Vector Retrieval Toggle (FAISS):** Turn semantic document search on or off.
- **BM25 Keyword Fusion Toggle (RRF):** Combines exact keyword matching with FAISS semantic search via Reciprocal Rank Fusion.
- **Cross-Encoder Reranking Toggle:** Jointly scores `(query, chunk)` pairs to push the most relevant chunks to the top.
- **Knowledge Graph Toggle (Neo4j):** Enriches answers with structured scheme, subsidy, eligibility, and official relationships.
- **Source Inspector:** Expand under any answer to inspect the exact Neo4j triples and retrieved document chunks used.
- **Interactive Graph Explorer:** Toggle in the sidebar to drag, zoom, and explore the Neo4j Knowledge Graph inside Streamlit using Pyvis.