# Hybrid RAG Framework with LangGraph and FastAPI

This project implements a multi-agent Retrieval Augmented Generation (RAG) framework. It features a FastAPI backend, a LangGraph-powered core for managing the RAG pipeline, and capabilities for hybrid retrieval (sparse vectors, dense vectors, and knowledge graph lookups).

**Key Features:**
*   **Document Upload**: Supports PDF and DOCX file uploads.
*   **Automatic Processing**: Ingested documents are processed to extract text, generate sparse and dense vectors, and build a knowledge graph (optional Neo4j integration).
*   **Hybrid Retrieval**: The RAG pipeline uses a combination of sparse (TF-IDF like), dense (OpenAI like embeddings), and knowledge graph lookups to find relevant context.
*   **LangGraph Core**: The RAG pipeline is orchestrated using LangGraph, managing the flow between different processing agents (query analysis, retrieval, aggregation, answer generation).
*   **FastAPI Backend**: Exposes API endpoints for document upload, chat interaction, data inspection, and evaluation.
*   **Mocked Components**: Utilizes mocked OpenAI components for embeddings and LLM responses by default, allowing core functionality to be tested without API keys.
*   **Neo4j Integration**: Optionally stores and retrieves from a Neo4j knowledge graph. Falls back gracefully if Neo4j is unavailable.
*   **Ragas Evaluation**: Includes an endpoint to trigger RAG pipeline evaluation using Ragas (currently on mock data and with experimental LLM mocking for some Ragas metrics).
*   **Token Counting**: Implements `tiktoken`-based counting for simulated LLM interactions.

## Project Structure

```
rag_hybrid_app/
├── api/                  # FastAPI application, endpoints
├── core/                 # LangGraph RAG pipeline logic (graph.py)
├── ingestion/            # Document processing, vector generation, KG creation
├── evaluation/           # Ragas evaluation scripts
├── data/                 # (Intended for storing uploaded files/data - currently not used for persistent storage)
├── tests/                # (Placeholder for future unit/integration tests)
├── README.md             # This file
└── requirements.txt      # Python dependencies
```

## Getting Started

Follow these instructions to set up and run the project locally.

### 1. Clone the Repository

```bash
git clone <repository_url> # Replace <repository_url> with the actual URL
cd rag_hybrid_app
```

### 2. Create and Activate a Python Virtual Environment

It's highly recommended to use a virtual environment to manage project dependencies.

```bash
# For Python 3
python -m venv venv
# Activate the virtual environment
# On macOS and Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

### 3. Install Dependencies

Install all required packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional)

The application can run with mocked components without these. However, if you want to use actual OpenAI services or connect to a running Neo4j instance, you'll need to set these environment variables.

You can set them in your shell, or create a `.env` file and use a library like `python-dotenv` (though `python-dotenv` is not explicitly added as a dependency in this version, you would need to add it and load it in `api/main.py` if you choose this method).

*   **OpenAI API Key (for actual OpenAI calls)**:
    The current application uses mocked OpenAI clients for core functionality like dense embeddings and answer generation. If you were to switch to real OpenAI calls (by modifying the code), you would need this:
    ```bash
    export OPENAI_API_KEY="your_openai_api_key"
    ```
    Ragas evaluation might also attempt to use this key for its LLM-based metrics if not fully covered by internal mocks.

*   **Neo4j Connection Details (for full KG features)**:
    The application attempts to connect to Neo4j if these variables are set. If not, or if Neo4j is unavailable, KG storage in Neo4j will be skipped.
    ```bash
    export NEO4J_URI="bolt://localhost:7687" # Default URI
    export NEO4J_USER="neo4j"               # Default user
    export NEO4J_PASSWORD="your_neo4j_password" # Change to your Neo4j password
    ```

**Note on Mocking**: By default, critical components like OpenAI API calls for embeddings, LLM responses for KG extraction, and answer generation are **mocked**. This means you can run and test the application flow without an `OPENAI_API_KEY`. The mock data and behaviors are defined within the respective Python modules (e.g., `ingestion/vector_generation.py`, `core/graph.py`).

### 5. Running the FastAPI Application

The FastAPI application is served using Uvicorn.

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
*   `api.main:app`: Points to the FastAPI `app` instance in `api/main.py`.
*   `--reload`: Enables auto-reloading when code changes (useful for development).
*   `--host 0.0.0.0`: Makes the server accessible from your local network.
*   `--port 8000`: Runs on port 8000.

You should see output indicating the server is running, e.g.:
`INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)`

### 6. Interacting with the API

You can use tools like `curl`, Postman, or Insomnia to interact with the API endpoints. The API documentation (Swagger UI) is available at `http://localhost:8000/docs` when the server is running.

#### Example API Calls (using `curl`):

**a. Upload a Document:**
Create a sample PDF or DOCX file (e.g., `sample.pdf`).

```bash
curl -X POST -F "file=@/path/to/your/sample.pdf" http://localhost:8000/upload_document/
```
(Replace `/path/to/your/sample.pdf` with the actual path to your file.)
This will upload the document, process it (text extraction, mock vector/KG generation), and update the mock data stores used by the RAG graph.

**b. Chat with the RAG Pipeline:**
This endpoint uses the data processed from uploaded documents (due to the mock data synchronization).

```bash
curl -X POST -H "Content-Type: application/json"      -d '{"query": "What is this document about?"}'      http://localhost:8000/chat/
```

To query about a specific document (assuming `sample.pdf` was its filename/doc_id):
```bash
curl -X POST -H "Content-Type: application/json"      -d '{"query": "Summarize sample.pdf", "doc_id": "sample.pdf"}'      http://localhost:8000/chat/
```

**c. View Ingested Data (Mock Stores):**
These endpoints help inspect the data that was "ingested" and is available to the RAG pipeline via its internal mock stores.

*   View vectors generated by the ingestion process (from `ingestion.vector_generation` store):
    ```bash
    curl http://localhost:8000/view_vectors/sample.pdf
    ```
*   View KG data generated by the ingestion process (from `ingestion.kg_creation` store):
    ```bash
    curl http://localhost:8000/view_kg/sample.pdf
    ```
*   **Important for Debugging**: View data in the RAG graph's internal mock stores (from `core.graph` stores, which are updated by the upload endpoint):
    ```bash
    curl http://localhost:8000/view_graph_mock_data/sample.pdf
    ```

**d. Trigger RAG Evaluation (using mock data):**

```bash
curl -X POST -H "Content-Type: application/json"      -d '{"sample_size": 3}'      http://localhost:8000/evaluate_rag/
```
This will generate 3 mock RAG input-output pairs and run Ragas evaluation on them.

### 7. Accessing the Web UI

This application includes a simple web interface for easier interaction.

1.  **Start the FastAPI Server**: Ensure the Uvicorn server is running as described in section "5. Running the FastAPI Application".
    ```bash
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
    ```
2.  **Open in Browser**: Open your web browser and navigate to:
    ```
    http://localhost:8000/
    ```
    This will load the main page of the UI.

3.  **Using the UI**:
    *   **Document Upload**:
        *   Use the "Upload Document" section to choose a PDF or DOCX file from your computer.
        *   Click the "Upload Document" button.
        *   Status messages will indicate if the upload was successful or if there were errors.
        *   Upon successful upload of a single document, the "Document ID" field in the chat section might be auto-populated with the filename.
    *   **Chatting**:
        *   Type your query into the "Type your query..." input field.
        *   If you want to scope your query to a specific uploaded document, ensure its ID (usually the filename) is in the "(Optional) Document ID to query" field.
        *   Click the "Send" button or press Enter in the query input field.
        *   The chat history will display your message and the bot's response.
        *   Information like token counts and a context preview from the last RAG response will be shown below the chat input area.

### 8. (Optional) Setting up Neo4j Locally with Docker

If you want to test the Neo4j integration for knowledge graph storage:

1.  **Install Docker**: Follow instructions on the [official Docker website](https://docs.docker.com/get-docker/).
2.  **Run Neo4j Container**:
    ```bash
    docker run \
        --name neo4j-rag \
        -p 7474:7474 -p 7687:7687 \
        -d \
        -e NEO4J_AUTH=neo4j/your_neo4j_password \
        neo4j:latest
    ```
    *   Replace `your_neo4j_password` with a password of your choice.
    *   This will start a Neo4j instance. The Neo4j Browser will be available at `http://localhost:7474`, and the Bolt protocol (used by the Python driver) at `bolt://localhost:7687`.
3.  **Configure Environment Variables**: Make sure your `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` environment variables match the settings used when running the Docker container. For the command above:
    *   `NEO4J_URI="bolt://localhost:7687"`
    *   `NEO4J_USER="neo4j"`
    *   `NEO4J_PASSWORD="your_neo4j_password"`

With Neo4j running and environment variables set, the application will attempt to store and retrieve knowledge graph data in it.

## Development Notes

*   **Mocking**: As mentioned, critical LLM-dependent parts are mocked. To use real OpenAI models, you would need to:
    *   Replace `MockOpenAIClient` instances with `openai.OpenAI()` (or `ChatOpenAI` for Langchain components).
    *   Ensure your `OPENAI_API_KEY` is correctly set.
    *   Adjust prompts and model parameters as needed.
*   **Error Handling**: Basic error handling is in place. More sophisticated error management would be needed for a production system.
*   **Testing**: The `tests/` directory is a placeholder. Formal unit and integration tests should be developed.
*   **Data Persistence**: Currently, vector stores and JSON KGs are in-memory. For production, you'd replace these with persistent solutions (e.g., vector databases like FAISS/Chroma/Weaviate, and proper file storage or a database for KGs if not using Neo4j exclusively).

This `README.md` provides comprehensive instructions for setting up, running, and interacting with the application.
