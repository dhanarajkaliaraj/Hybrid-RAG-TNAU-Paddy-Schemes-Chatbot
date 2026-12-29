FROM python:3.12-slim

# Prevent Python from buffering logs and creating .pyc files
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Set working directory (Streamlit 1.10+ should not run from root "/")
WORKDIR /app

# Install minimal system dependencies needed for building packages & healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (for better Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the Cross-Encoder model into the image so runtime is 100% offline & fast
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"

# Force offline mode at runtime (eliminates HF Hub unauthenticated warnings)
ENV HF_HUB_OFFLINE=1

# Copy your application code and pre-built FAISS index
COPY app.py hybrid_rag.py graph_viz.py ./
COPY faiss_tnau_index/ ./faiss_tnau_index/

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]