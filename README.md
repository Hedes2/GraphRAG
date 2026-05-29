# GraphRAG with Llama 3.1

A Graph-enhanced Retrieval-Augmented Generation (RAG) pipeline that combines **knowledge graph traversal** with **vector similarity search** to deliver more accurate and context-aware answers. Built using LangChain, Neo4j, and locally-hosted Llama 3.1 via Ollama.

---

## Overview

Traditional RAG systems retrieve relevant document chunks using vector similarity alone, which can miss relational context between entities. This project addresses that limitation by constructing a **knowledge graph** from unstructured text and combining **graph-based retrieval** with **vector retrieval** into a unified pipeline.

The result is a hybrid retrieval system that understands both the semantic meaning of a query and the structural relationships between entities mentioned in the source data.

---

## Architecture

```
                      +-----------------+
                      |   User Query    |
                      +--------+--------+
                               |
               +---------------+---------------+
               |                               |
      +--------v--------+            +--------v--------+
      | Entity Extraction|            | Vector Retriever |
      | (Structured LLM) |            | (Hybrid Search)  |
      +--------+---------+            +--------+---------+
               |                               |
      +--------v---------+                     |
      | Graph Retriever   |                     |
      | (Fulltext Index + |                     |
      |  Cypher Traversal)|                     |
      +--------+----------+                     |
               |                               |
               +---------------+---------------+
                               |
                      +--------v--------+
                      | Combined Context |
                      +--------+--------+
                               |
                      +--------v--------+
                      |   Llama 3.1     |
                      |   (via Ollama)  |
                      +--------+--------+
                               |
                      +--------v--------+
                      |   Final Answer  |
                      +-----------------+
```

---

## What I Implemented

### 1. Knowledge Graph Construction
- Loaded unstructured text data and split it into chunks using `RecursiveCharacterTextSplitter`.
- Used `LLMGraphTransformer` with Llama 3.1 to automatically extract entities and relationships from text.
- Defined a constrained schema with allowed node types (`Person`, `Organization`, `Location`, `Food`, `Family`, `Concept`) and relationship types (`TAUGHT`, `INFLUENCED`, `WORKS_FOR`, `LOCATED_IN`, `CREATOR`, `PARENT_OF`, `KNOWS`).
- Stored the resulting graph documents in Neo4j with source document linking.

### 2. Graph Visualization
- Built an interactive graph visualization using `yfiles_jupyter_graphs` to explore the knowledge graph directly within the notebook.
- Connected to Neo4j via the Bolt driver and rendered all nodes and relationships.

### 3. Hybrid Vector Index
- Created a **hybrid search index** (vector + keyword) on the `Document` nodes in Neo4j using `Neo4jVector.from_existing_graph`.
- Used `mxbai-embed-large` (via Ollama) for generating embeddings locally.

### 4. Structured Entity Extraction
- Defined a Pydantic `Entities` model and used `llm.with_structured_output()` to extract entity names from user queries at runtime.
- This enables the system to identify which entities to look up in the knowledge graph.

### 5. Graph Retriever with Fulltext Search
- Created a **fulltext index** on entity IDs in Neo4j for fuzzy matching.
- Implemented a `graph_retriever` that takes a user question, extracts entities, queries the fulltext index with fuzzy matching (`~2`), and traverses the graph neighborhood to collect relationship context.

### 6. Unified RAG Chain
- Built a `full_retriever` function that merges results from both the graph retriever and the vector retriever.
- Composed a final LangChain LCEL chain: `full_retriever` -> `prompt` -> `Llama 3.1` -> `StrOutputParser`, producing a natural language answer grounded in both graph and vector context.

---

## Tech Stack

| Component           | Technology                                              |
|---------------------|---------------------------------------------------------|
| **LLM**             | Llama 3.1 (locally hosted via Ollama)                   |
| **Embeddings**      | mxbai-embed-large (via Ollama)                          |
| **Graph Database**  | Neo4j 5.22.0 (Dockerized, with APOC plugin)             |
| **Framework**       | LangChain, LangChain-Experimental, LangChain-Neo4j      |
| **Visualization**   | yfiles-jupyter-graphs                                   |
| **Containerization**| Docker & Docker Compose                                 |
| **Language**        | Python 3.14                                             |

---

## Project Structure

```
GraphRAG-with-Llama-3.1/
├── enhancing_rag_with_graph.ipynb   # Main notebook — full pipeline implementation
├── docker-compose.yaml              # Docker Compose config for Neo4j
├── neo4j/
│   └── Dockerfile                   # Custom Neo4j image with APOC plugin
├── dummytext.txt                    # Source text data (Caruso family narrative)
├── test_graph.py                    # Standalone script to test graph transformation
├── .env                             # Environment variables (Neo4j credentials)
├── .gitignore                       # Ignored files (.venv, .env, data/)
└── README.md
```

---

## Getting Started

### Prerequisites

- [Python 3.10+](https://www.python.org/downloads/)
- [Docker & Docker Compose](https://docs.docker.com/get-docker/)
- [Ollama](https://ollama.com/) installed and running

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/GraphRAG-with-Llama-3.1.git
cd GraphRAG-with-Llama-3.1
```

### 2. Pull the Required Ollama Models

```bash
ollama pull llama3.1
ollama pull mxbai-embed-large
```

### 3. Start Neo4j via Docker

```bash
docker-compose up -d
```

Once running, the Neo4j Browser will be accessible at [http://localhost:7474](http://localhost:7474).

### 4. Configure Environment Variables

Create a `.env` file in the project root (or update the existing one):

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
```

### 5. Set Up the Python Environment

```bash
python -m venv myenv
source myenv/bin/activate        # On Windows: myenv\Scripts\activate
```

### 6. Install Dependencies

```bash
pip install langchain langchain-community langchain-ollama langchain-experimental neo4j tiktoken yfiles_jupyter_graphs python-dotenv json-repair langchain-openai langchain_core langchain-neo4j
```

### 7. Run the Notebook

```bash
jupyter notebook enhancing_rag_with_graph.ipynb
```

Execute the cells sequentially to:
1. Load and chunk the source text
2. Extract entities and relationships into a knowledge graph
3. Store the graph in Neo4j and visualize it
4. Build hybrid vector and graph retrievers
5. Query the unified RAG chain with natural language questions

---

## Example Query

```python
chain.invoke("Who is Giovanni? Did she teach anyone about restaurants or cooking?")
```

**Response:**
> Giovanni Caruso was a man of the earth, a farmer who produced olives and grapes. He blended his harvest into exquisite oils and wines with his wife Maria, but there's no mention of him teaching others about cooking or restaurants.

---

## License

This project is intended for educational and research purposes.
