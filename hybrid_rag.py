import os
import re
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_neo4j import Neo4jGraph
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

FAISS_INDEX_PATH = "faiss_tnau_index"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

STOP_WORDS = {
    "what", "when", "where", "which", "whom", "whose", "this", "that",
    "these", "those", "with", "from", "about", "into", "over", "after",
    "under", "again", "further", "then", "once", "here", "there", "both",
    "each", "more", "most", "other", "some", "such", "only", "same",
    "than", "very", "just", "explain", "tell", "give", "show", "does",
    "have", "will", "would", "could", "should", "scheme", "schemes", "tamil", "nadu"
}


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


class HybridRAGPipeline:
    def __init__(self):
        # 1. Load FAISS Vector Store
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vector_store = FAISS.load_local(
            FAISS_INDEX_PATH,
            self.embeddings,
            allow_dangerous_deserialization=True
        )

        # 2. Build BM25 index directly from the documents stored inside FAISS
        self.all_docs = list(self.vector_store.docstore._dict.values())
        tokenized_corpus = [tokenize(doc.page_content) for doc in self.all_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 3. Load Cross-Encoder Reranker (runs locally on CPU/GPU)
        self.reranker = CrossEncoder(RERANKER_MODEL)

        # 4. Connect to Neo4j Knowledge Graph
        self.graph = Neo4jGraph(
            url=os.environ["NEO4J_URI"],
            username=os.environ["NEO4J_USERNAME"],
            password=os.environ["NEO4J_PASSWORD"],
            database=os.environ.get("NEO4J_DATABASE", "neo4j")
        )
        self.llm = ChatOpenAI(temperature=0.2, model="gpt-4o-mini")

    def retrieve_bm25(self, query: str, k: int = 10):
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.all_docs[i] for i in top_indices if scores[i] > 0]

    def reciprocal_rank_fusion(self, result_lists, rrf_k: int = 60):
        """Fuse dense (FAISS) and sparse (BM25) rankings into one deduplicated list."""
        fused_scores = {}
        doc_map = {}

        for doc_list in result_lists:
            for rank, doc in enumerate(doc_list):
                key = doc.page_content
                doc_map[key] = doc
                fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[key] for key, _ in ranked]

    def rerank_docs(self, query: str, docs, top_k: int = 4):
        """Score (query, document) pairs jointly using a Cross-Encoder."""
        if not docs:
            return []
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]

    def retrieve_vector(self, query: str, k: int = 4, use_bm25: bool = True, use_rerank: bool = True):
        # Fetch a wider shortlist (candidate pool) before fusion/reranking
        fetch_k = max(k * 3, 12) if (use_bm25 or use_rerank) else k
        faiss_docs = self.vector_store.similarity_search(query, k=fetch_k)

        if use_bm25:
            bm25_docs = self.retrieve_bm25(query, k=fetch_k)
            candidates = self.reciprocal_rank_fusion([faiss_docs, bm25_docs])
        else:
            candidates = faiss_docs

        if use_rerank:
            return self.rerank_docs(query, candidates[:fetch_k], top_k=k)
        return candidates[:k]

    def retrieve_graph(self, query: str, limit: int = 25):
        raw_words = [w.strip("?,.'\"():;").lower() for w in query.split()]
        keywords = [w for w in raw_words if len(w) > 2 and w not in STOP_WORDS]

        if not keywords:
            keywords = [w for w in raw_words if len(w) > 2]
        if not keywords:
            return []

        cypher = """
        MATCH (n)-[r]->(m)
        WHERE any(kw IN $keywords WHERE
            toLower(coalesce(n.id, '')) CONTAINS kw
            OR toLower(coalesce(m.id, '')) CONTAINS kw
            OR any(k IN keys(n) WHERE toLower(toString(n[k])) CONTAINS kw)
            OR any(k IN keys(m) WHERE toLower(toString(m[k])) CONTAINS kw)
        )
        WITH n, r, m,
             size([kw IN $keywords WHERE
                toLower(coalesce(n.id, '')) CONTAINS kw
                OR toLower(coalesce(m.id, '')) CONTAINS kw
             ]) AS score
        ORDER BY score DESC
        RETURN
            n.id AS source,
            labels(n) AS source_labels,
            properties(n) AS source_props,
            type(r) AS relationship,
            m.id AS target,
            labels(m) AS target_labels,
            properties(m) AS target_props
        LIMIT $limit
        """
        results = self.graph.query(cypher, params={"keywords": keywords, "limit": limit})

        facts = []
        for row in results:
            src_label = ", ".join(l for l in row["source_labels"] if l != "__Entity__")
            tgt_label = ", ".join(l for l in row["target_labels"] if l != "__Entity__")

            src_extras = {k: v for k, v in (row["source_props"] or {}).items() if k != "id" and v}
            tgt_extras = {k: v for k, v in (row["target_props"] or {}).items() if k != "id" and v}

            fact = f"{row['source']} ({src_label}) --[{row['relationship']}]--> {row['target']} ({tgt_label})"
            if src_extras:
                fact += f" | {row['source']} details: {src_extras}"
            if tgt_extras:
                fact += f" | {row['target']} details: {tgt_extras}"
            facts.append(fact)

        return facts

    def answer(
        self,
        query: str,
        use_vector: bool = True,
        use_bm25: bool = True,
        use_rerank: bool = True,
        use_graph: bool = True,
        k: int = 4
    ):
        vector_docs = (
            self.retrieve_vector(query, k=k, use_bm25=use_bm25, use_rerank=use_rerank)
            if use_vector else []
        )
        graph_facts = self.retrieve_graph(query) if use_graph else []

        vector_context = (
            "\n\n---\n\n".join([d.page_content for d in vector_docs])
            if vector_docs else "None (Vector retrieval disabled)"
        )
        graph_context = (
            "\n".join(graph_facts)
            if graph_facts else "None (Knowledge Graph disabled or no matching entities)"
        )

        prompt = ChatPromptTemplate.from_template("""
You are a helpful agricultural assistant specializing in Tamil Nadu Paddy Schemes from the TNAU Agritech Portal.
Answer the user's question accurately using ONLY the provided context. If the answer isn't in the context, state that you don't have enough information.

### Document Context (FAISS + BM25 + Rerank):
{vector_context}

### Knowledge Graph Relationships (Neo4j):
{graph_context}

### Question:
{question}

### Answer:
""")
        chain = prompt | self.llm
        response = chain.invoke({
            "vector_context": vector_context,
            "graph_context": graph_context,
            "question": query
        })

        return {
            "answer": response.content,
            "vector_docs": vector_docs,
            "graph_facts": graph_facts
        }


if __name__ == "__main__":
    rag = HybridRAGPipeline()
    res = rag.answer("What is the subsidy and who to contact for Seed Village Scheme?")
    print("ANSWER:\n", res["answer"])
    print("\nVECTOR CHUNKS:", len(res["vector_docs"]), "| GRAPH FACTS:", len(res["graph_facts"]))