from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from fastapi.staticfiles import StaticFiles # Import StaticFiles
from fastapi.responses import HTMLResponse # Import HTMLResponse
import os
import sys
import json
import pathlib # For path operations

# Add parent directory to sys.path to allow imports from sibling directories
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from ingestion.file_processing import process_document
from ingestion.vector_generation import generate_sparse_vectors, generate_dense_vectors, document_vectors
from ingestion.kg_creation import create_knowledge_graph_for_document, document_kgs_json, neo4j_store
from core.graph import build_graph, HybridRAGState

app = FastAPI(title="Hybrid RAG API")

# --- Determine Static Files Path ---
# Get the directory of the current file (main.py)
# api_dir = os.path.dirname(os.path.abspath(__file__)) # This gives the /api directory
# static_files_dir = os.path.join(api_dir, "static")
# Using pathlib for a more robust way to define paths relative to this file.
api_dir = pathlib.Path(__file__).parent
static_files_dir = api_dir / "static"


# --- Mount Static Files Directory ---
# This will serve files from `rag_hybrid_app/api/static` under the `/static` path.
# For example, `rag_hybrid_app/api/static/styles.css` will be accessible at `http://host/static/styles.css`
app.mount("/static", StaticFiles(directory=static_files_dir), name="static")


# --- Compile the graph when the API starts up ---
rag_graph = build_graph()
print("Hybrid RAG graph compiled successfully.")

# --- FastAPI Event Handlers ---
@app.on_event("shutdown")
def shutdown_event():
    if neo4j_store and neo4j_store._driver:
        neo4j_store.close()
        print("FastAPI shutdown: Neo4j connection closed if it was open.")
    else:
        print("FastAPI shutdown: Neo4j connection was not open or store not initialized.")


# --- API Endpoints ---

# Serve the main HTML page for the UI
@app.get("/", response_class=HTMLResponse)
async def get_ui_page():
    index_html_path = static_files_dir / "index.html"
    try:
        with open(index_html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html not found. Ensure static files are correctly placed.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading index.html: {str(e)}")


@app.post("/upload_document/")
async def upload_document_endpoint(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    doc_id = file.filename

    try:
        extracted_text = await process_document(file)

        # (Logic for handling empty text and updating graph's mock stores - remains the same as per Turn 13 / Step 7)
        if not extracted_text or not extracted_text.strip():
            from core.graph import document_texts as graph_doc_texts,                                    document_vectors as graph_doc_vectors,                                    document_kgs_json as graph_doc_kgs
            graph_doc_texts[doc_id] = "" # Ensure empty text is stored if doc is empty
            graph_doc_vectors["sparse"].pop(doc_id, None)
            graph_doc_vectors["dense"].pop(doc_id, None)
            graph_doc_kgs.pop(doc_id, None)
            return {
                "filename": doc_id,
                "message": "Document is empty or contains no processable text. No vectors or KG generated."
            }

        response_payload = {
            "filename": doc_id,
            "content_type": file.content_type,
            "extracted_text_length": len(extracted_text),
            "extracted_text_preview": extracted_text[:200] + "..."
        }

        from core.graph import document_texts as graph_doc_texts,                                document_vectors as graph_doc_vectors,                                document_kgs_json as graph_doc_kgs
        graph_doc_texts[doc_id] = extracted_text

        sparse_vec = generate_sparse_vectors(doc_id, extracted_text)
        if sparse_vec is not None:
             graph_doc_vectors["sparse"][doc_id] = {"text": "mock sparse vector placeholder after upload"} # Simplified for graph

        dense_vec_data = generate_dense_vectors(doc_id, extracted_text)
        dense_vec, dense_tokens_used = (None, 0)
        if dense_vec_data:
            dense_vec, dense_tokens_used = dense_vec_data
            if dense_vec is not None:
                import numpy as np
                graph_doc_vectors["dense"][doc_id] = np.array(dense_vec)

        response_payload["sparse_vector_generated"] = sparse_vec is not None
        response_payload["dense_vector_generated"] = dense_vec is not None
        if dense_vec is not None:
            response_payload["openai_embedding_tokens_used"] = dense_tokens_used

        kg_triplets, kg_llm_tokens, kg_entities_neo4j, kg_rels_neo4j = create_knowledge_graph_for_document(
            doc_id, extracted_text, store_in_neo4j=True, save_as_json=True
        )
        if kg_triplets:
            graph_doc_kgs[doc_id] = kg_triplets

        response_payload["kg_extraction_llm_tokens_used"] = kg_llm_tokens
        response_payload["knowledge_graph_generated"] = bool(kg_triplets)
        if kg_triplets:
            response_payload["knowledge_graph_triplets_count"] = len(kg_triplets)
        if neo4j_store and neo4j_store._driver:
             response_payload["neo4j_entities_processed"] = kg_entities_neo4j
             response_payload["neo4j_relationships_processed"] = kg_rels_neo4j
        else:
            response_payload["neo4j_storage_status"] = "Skipped or connection unavailable"
        response_payload["kg_stored_in_json_preview"] = doc_id in document_kgs_json

        return response_payload

    except HTTPException as he:
        raise he
    except Exception as e:
        import traceback
        print(f"Error in upload_document_endpoint: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")


@app.post("/chat/")
async def chat_endpoint(query: str = Body(..., embed=True), doc_id: Optional[str] = Body(None, embed=True)):
    # (Chat endpoint logic remains the same as per Turn 13 / Step 7)
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    initial_state: HybridRAGState = {
        "query": query, "doc_id": doc_id, "sparse_retrieved_docs": None, "dense_retrieved_docs": None,
        "kg_retrieved_info": None, "aggregated_context": None, "answer": None,
        "llm_input_tokens": 0, "llm_output_tokens": 0, "error_message": None
    }
    try:
        final_state = await rag_graph.ainvoke(initial_state)
        if final_state.get("error_message"):
            # If error_handler_node populated an answer, use it.
            if final_state.get("answer"):
                 return {
                    "query": query, "answer": final_state["answer"],
                    "llm_input_tokens": final_state.get("llm_input_tokens", 0),
                    "llm_output_tokens": final_state.get("llm_output_tokens", 0),
                    "warning": f"Error during processing: {final_state['error_message']}"
                }
            # Otherwise, raise a generic HTTP exception with the error message from the graph.
            raise HTTPException(status_code=500, detail=f"Graph error: {final_state['error_message']}")

        return {
            "query": query, "answer": final_state.get("answer", "No answer generated by the graph."),
            "llm_input_tokens": final_state.get("llm_input_tokens", 0),
            "llm_output_tokens": final_state.get("llm_output_tokens", 0),
            "retrieved_context_preview": final_state.get("aggregated_context", "")[:200] + "..."
        }
    except Exception as e:
        import traceback
        print(f"Error during RAG graph invocation: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Error processing chat request: {str(e)}")

# --- Evaluation Endpoint (remains the same) ---
from evaluation.evaluator import generate_synthetic_ragas_dataset, run_ragas_evaluation # Ensure this is imported
# import asyncio # Already imported if evaluator needs it (typically yes for async Ragas)

@app.post("/evaluate_rag/")
async def evaluate_rag_endpoint(sample_size: Optional[int] = Body(5, embed=True)):
    # (Evaluation endpoint logic remains the same as per Turn 15 / Step 8)
    mock_graph_outputs_for_eval = []
    for i in range(sample_size):
        mock_graph_outputs_for_eval.append({
            "query": f"Sample query {i+1}: What is topic {i+1}?",
            "answer": f"Generated answer for topic {i+1}.", # Replace with actual graph call if desired
            "aggregated_context": f"Mock context for topic {i+1}." # Replace with actual graph call
        })
    if not mock_graph_outputs_for_eval:
        raise HTTPException(status_code=400, detail="No data for evaluation.")
    try:
        synthetic_dataset = await generate_synthetic_ragas_dataset(mock_graph_outputs_for_eval)
        if not synthetic_dataset or len(synthetic_dataset) == 0:
            raise HTTPException(status_code=500, detail="Failed to generate dataset for Ragas.")

        evaluation_result = await run_ragas_evaluation(synthetic_dataset)

        if not evaluation_result:
            raise HTTPException(status_code=500, detail="Ragas evaluation failed or returned no result.")

        result_dict = evaluation_result # Ragas results often are dict-like
        if hasattr(evaluation_result, 'to_dict'): # For Ragas Result object
            result_dict = evaluation_result.to_dict()
        elif not isinstance(evaluation_result, dict):
            # Fallback if it's not a dict and doesn't have to_dict()
            try:
                result_dict = dict(evaluation_result) # Try to cast if it's items-like
            except (TypeError, ValueError):
                result_dict = {"error": "Unrecognized Ragas result format.", "data_type": str(type(evaluation_result))}
                print(f"Unrecognized Ragas result format: {type(evaluation_result)}")

        return {
            "message": "RAG evaluation completed.",
            "dataset_size": len(synthetic_dataset),
            "evaluation_scores": result_dict
        }
    except HTTPException as he: raise he
    except Exception as e:
        import traceback
        print(f"Error during RAG evaluation endpoint: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Error during RAG evaluation: {str(e)}")


# --- Inspection Endpoints (remain the same) ---
@app.get("/view_vectors/{doc_id}")
async def view_vectors_endpoint(doc_id: str):
    # (Logic remains the same)
    if doc_id not in document_vectors["sparse"] and doc_id not in document_vectors["dense"]:
        raise HTTPException(status_code=404, detail="Doc ID not found in ingestion vector store.")
    return {
        "doc_id": doc_id, "source": "ingestion.vector_generation stores",
        "has_sparse_vector": doc_id in document_vectors["sparse"],
        "sparse_vector_preview": str(document_vectors["sparse"].get(doc_id))[:200] + "..." if document_vectors["sparse"].get(doc_id) is not None else "N/A",
        "has_dense_vector": doc_id in document_vectors["dense"],
        "dense_vector_preview": str(document_vectors["dense"].get(doc_id)[:5]) + "..." if document_vectors["dense"].get(doc_id) is not None else "N/A"
    }

@app.get("/view_kg/{doc_id}")
async def view_kg_endpoint(doc_id: str):
    # (Logic remains the same)
    if doc_id not in document_kgs_json:
        raise HTTPException(status_code=404, detail="Doc ID not found in ingestion JSON KG store.")
    return {"doc_id": doc_id, "source": "ingestion.kg_creation store", "kg_triplets": document_kgs_json.get(doc_id)}

@app.get("/view_graph_mock_data/{doc_id}")
async def view_graph_mock_data_endpoint(doc_id: str):
    # (Logic remains the same)
    from core.graph import document_texts as graph_doc_texts,                            document_vectors as graph_doc_vectors,                            document_kgs_json as graph_doc_kgs
    if doc_id not in graph_doc_texts: # Check against graph's text store as primary reference
        raise HTTPException(status_code=404, detail=f"Doc ID '{doc_id}' not found in core.graph mock data stores (checked document_texts).")
    return {
        "doc_id": doc_id, "source": "core.graph.py mock stores",
        "text_present_in_graph_store": graph_doc_texts.get(doc_id, None) is not None,
        "text_preview": (graph_doc_texts.get(doc_id, "")[:200] + "...") if graph_doc_texts.get(doc_id) else "N/A",

        "has_sparse_vector_in_graph_mock": doc_id in graph_doc_vectors["sparse"],
        "sparse_vector_preview_in_graph_mock": str(graph_doc_vectors["sparse"].get(doc_id))[:200] + "..." if graph_doc_vectors["sparse"].get(doc_id) is not None else "N/A",

        "has_dense_vector_in_graph_mock": doc_id in graph_doc_vectors["dense"],
        "dense_vector_preview_in_graph_mock": str(graph_doc_vectors["dense"].get(doc_id)[:5]) + "..." if graph_doc_vectors["dense"].get(doc_id) is not None else "N/A",

        "has_kg_in_graph_mock": doc_id in graph_doc_kgs,
        "kg_triplets_count_in_graph_mock": len(graph_doc_kgs.get(doc_id, [])),
        "kg_preview_in_graph_mock": graph_doc_kgs.get(doc_id, [])[:2] # Show first 2 triplets
    }
