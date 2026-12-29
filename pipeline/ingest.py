import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_neo4j import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer

load_dotenv()

MD_FILE = "tnau_paddy_schemes.md"
FAISS_INDEX_PATH = "faiss_tnau_index"

def build_hybrid_stores():
    print("1. Loading Markdown file...")
    loader = TextLoader(MD_FILE, encoding="utf-8")
    docs = loader.load()

    # Split into manageable chunks that preserve Markdown tables
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n---\n", "\n## ", "\n# ", "\n\n", "\n", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"   Created {len(chunks)} document chunks.")

    # --- A. Build & Save FAISS Vector Store ---
    print("2. Building FAISS vector index...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(FAISS_INDEX_PATH)
    print(f"   Saved FAISS index to '{FAISS_INDEX_PATH}'.")

    # --- B. Build & Populate Neo4j Knowledge Graph ---
    print("3. Connecting to Neo4j...")
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"],
        username=os.environ["NEO4J_USERNAME"],
        password=os.environ["NEO4J_PASSWORD"],
        database=os.environ.get("NEO4J_DATABASE", "neo4j")
    )

    # Clear existing graph data if re-running (optional)
    graph.query("MATCH (n) DETACH DELETE n")

    print("4. Extracting entities and relationships via LLMGraphTransformer...")
    llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")

    # Guide the extractor strictly to TNAU Paddy Scheme domain concepts
    llm_transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=["Scheme", "Subsidy", "Eligibility", "Official", "Component", "Crop", "Location"],
        allowed_relationships=[
            "OFFERS_SUBSIDY",
            "HAS_ELIGIBILITY",
            "IMPLEMENTED_BY",
            "CONTACT_OFFICIAL",
            "INCLUDES_COMPONENT",
            "APPLIES_TO"
        ],
        node_properties=True,
        relationship_properties=False
    )

    # Process a batch (increase or remove slice once verified)
    graph_documents = llm_transformer.convert_to_graph_documents(chunks[:25])
    print(f"   Extracted {len(graph_documents)} graph documents.")

    print("5. Saving Knowledge Graph to Neo4j...")
    graph.add_graph_documents(
        graph_documents,
        baseEntityLabel=True,
        include_source=True
    )
    graph.refresh_schema()
    print("\nSuccess! Both FAISS and Neo4j are populated.")

if __name__ == "__main__":
    build_hybrid_stores()