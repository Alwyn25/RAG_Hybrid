from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from typing import List, Optional
import os
import sys
import json # For pretty printing graph output if needed for debugging

# Add parent directory to sys.path to allow imports from sibling directories
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from ingestion.file_processing import process_document
from ingestion.vector_generation import generate_sparse_vectors, generate_dense_vectors, document_vectors
from ingestion.kg_creation import create_knowledge_graph_for_document, document_kgs_json, neo4j_store

# Import the graph builder and the state definition from core.graph
from core.graph import build_graph, HybridRAGState # Assuming graph.py is in core directory

# Add new imports for evaluation
from evaluation.evaluator import generate_synthetic_ragas_dataset, run_ragas_evaluation
import asyncio # For running async evaluator functions


app = FastAPI(title="Hybrid RAG API")

# --- Compile the graph when the API starts up ---
# This makes the graph ready to be used by requests.
rag_graph = build_graph()
print("Hybrid RAG graph compiled successfully.")

# --- FastAPI Event Handlers ---
@app.on_event("shutdown")
def shutdown_event():
    if neo4j_store and neo4j_store._driver: # Check if neo4j_store and its driver exist
        neo4j_store.close()
        print("FastAPI shutdown: Neo4j connection closed if it was open.")
    else:
        print("FastAPI shutdown: Neo4j connection was not open or store not initialized.")


# --- API Endpoints ---
@app.get("/")
async def root():
    return {"message": "Welcome to the Hybrid RAG API!"}

@app.post("/upload_document/")
async def upload_document_endpoint(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="No file uploaded.")
    
    doc_id = file.filename 
    # In a real system, ensure doc_id is unique and sanitized.
    # Also, consider handling file storage properly. For now, it's processed in memory.

    try:
        extracted_text = await process_document(file)
        
        # Import graph's mock stores here to modify them
        from core.graph import document_texts as graph_doc_texts, \
                               document_vectors as graph_doc_vectors, \
                               document_kgs_json as graph_doc_kgs

        if not extracted_text or not extracted_text.strip():
            # If, after processing, the text is still empty, update mock stores accordingly
            graph_doc_texts.pop(doc_id, None) # Use pop with default to avoid KeyError
            graph_doc_vectors["sparse"].pop(doc_id, None)
            graph_doc_vectors["dense"].pop(doc_id, None)
            graph_doc_kgs.pop(doc_id, None)
            return {
                "filename": doc_id,
                "message": "Document is empty or contains no processable text. No vectors or KG generated for graph's mock store."
            }

        response_payload = {
            "filename": doc_id,
            "content_type": file.content_type,
            "extracted_text_length": len(extracted_text),
            "extracted_text_preview": extracted_text[:200] + "..."
        }
        
        graph_doc_texts[doc_id] = extracted_text

        # Vector Generation (using ingestion functions which update their own stores)
        sparse_vec_ingestion = generate_sparse_vectors(doc_id, extracted_text) 
        dense_vec_data_ingestion = generate_dense_vectors(doc_id, extracted_text)
        
        # Now, update the graph's mock stores with data from this ingestion
        if sparse_vec_ingestion is not None:
            # The graph's sparse retriever expects a dict of term frequencies for mock
            # generate_sparse_vectors from ingestion returns a SciPy sparse matrix.
            # This is a mismatch due to mock setup. For now, store a placeholder or simple representation.
            # A better mock would involve making ingestion's generate_sparse_vectors return what graph expects,
            # or making graph's sparse_retriever_node handle the SciPy matrix.
            # Simplest placeholder for graph's mock store:
            graph_doc_vectors["sparse"][doc_id] = {"mock_feature_term": 1.0, "upload_term": 1.0} # Placeholder
        else:
            graph_doc_vectors["sparse"].pop(doc_id, None)

        dense_vec, dense_tokens_used = (None, 0)
        if dense_vec_data_ingestion:
            dense_vec, dense_tokens_used = dense_vec_data_ingestion
            if dense_vec is not None: 
                import numpy as np
                graph_doc_vectors["dense"][doc_id] = np.array(dense_vec) # Graph expects np.array
            else:
                graph_doc_vectors["dense"].pop(doc_id, None)
        else:
            graph_doc_vectors["dense"].pop(doc_id, None)


        response_payload["sparse_vector_generated_ingestion"] = sparse_vec_ingestion is not None
        response_payload["dense_vector_generated_ingestion"] = dense_vec is not None
        if dense_vec is not None:
            response_payload["openai_embedding_tokens_used_ingestion"] = dense_tokens_used
        
        # KG Creation (using ingestion functions)
        kg_triplets_ingestion, kg_llm_tokens, kg_entities_neo4j, kg_rels_neo4j = create_knowledge_graph_for_document(
            doc_id, 
            extracted_text,
            store_in_neo4j=True, 
            save_as_json=True # Saves to ingestion.kg_creation.document_kgs_json
        )
        # Update graph's mock KG store
        if kg_triplets_ingestion:
            graph_doc_kgs[doc_id] = kg_triplets_ingestion
        else:
            graph_doc_kgs.pop(doc_id, None)

        response_payload["kg_extraction_llm_tokens_used_ingestion"] = kg_llm_tokens
        response_payload["knowledge_graph_generated_ingestion"] = bool(kg_triplets_ingestion)
        if kg_triplets_ingestion:
            response_payload["knowledge_graph_triplets_count_ingestion"] = len(kg_triplets_ingestion)
        
        if neo4j_store and neo4j_store._driver:
             response_payload["neo4j_entities_processed"] = kg_entities_neo4j
             response_payload["neo4j_relationships_processed"] = kg_rels_neo4j
        else:
            response_payload["neo4j_storage_status"] = "Neo4j skipped or connection unavailable during ingestion"
        
        response_payload["kg_stored_in_ingestion_json_preview"] = doc_id in document_kgs_json # from kg_creation
        response_payload["graph_mock_data_updated_for_doc_id"] = doc_id

        return response_payload
        
    except HTTPException as he:
        raise he
    except Exception as e:
        import traceback
        print(f"Error in upload_document_endpoint: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred during document processing: {str(e)}")


@app.post("/chat/")
async def chat_endpoint(query: str = Body(..., embed=True), doc_id: Optional[str] = Body(None, embed=True)):
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    print(f"Chat endpoint received query: '{query}', doc_id: '{doc_id}'")

    # Prepare initial state for the graph
    initial_state: HybridRAGState = {
        "query": query,
        "doc_id": doc_id, # Pass doc_id to the graph state if provided
        "sparse_retrieved_docs": None,
        "dense_retrieved_docs": None,
        "kg_retrieved_info": None,
        "aggregated_context": None,
        "answer": None,
        "llm_input_tokens": 0,
        "llm_output_tokens": 0,
        "error_message": None
    }

    try:
        # Invoke the graph.
        final_state = await rag_graph.ainvoke(initial_state) 

        if final_state.get("error_message"):
            answer = final_state.get("answer", f"An error occurred: {final_state['error_message']}")
            return {
                "query": query,
                "answer": answer, # Error handler node should populate answer
                "llm_input_tokens": final_state.get("llm_input_tokens", 0),
                "llm_output_tokens": final_state.get("llm_output_tokens", 0),
                "warning": f"There was an error during processing: {final_state['error_message']}"
            }

        return {
            "query": query,
            "answer": final_state.get("answer", "No answer generated."),
            "llm_input_tokens": final_state.get("llm_input_tokens", 0),
            "llm_output_tokens": final_state.get("llm_output_tokens", 0),
            "retrieved_context_preview": final_state.get("aggregated_context", "")[:200] + "..."
        }
    except Exception as e:
        import traceback
        print(f"Error during RAG graph invocation: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Error processing chat request: {str(e)}")

@app.post("/evaluate_rag/")
async def evaluate_rag_endpoint(
    sample_size: Optional[int] = Body(5, embed=True) # Number of mock samples to generate
):
    print(f"RAG evaluation endpoint called. Generating {sample_size} mock samples for evaluation.")

    # 1. Generate or retrieve data for evaluation
    # For this example, we'll create mock graph outputs.
    # In a real app, you might pull recent query-answer pairs from a log,
    # or run a predefined set of test queries through your RAG graph.
    
    mock_graph_outputs_for_eval = []
    for i in range(sample_size):
        mock_graph_outputs_for_eval.append({
            "query": f"Sample query {i+1}: What is topic {i+1}?",
            # Simulate invoking the graph to get answer and context for these queries
            # For simplicity, we'll use placeholder answer and context.
            # Ideally, you'd run actual queries through your rag_graph.invoke() here.
            "answer": f"This is a generated answer for topic {i+1} based on mock context.",
            "aggregated_context": f"Mock context for topic {i+1}: Details about A, B, C related to topic {i+1}."
            # "llm_input_tokens": ..., "llm_output_tokens": ... # if needed by evaluator
        })

    if not mock_graph_outputs_for_eval:
        raise HTTPException(status_code=400, detail="No data available or generated for evaluation.")

    try:
        # 2. Generate Ragas dataset
        synthetic_dataset = await generate_synthetic_ragas_dataset(mock_graph_outputs_for_eval)
        
        if not synthetic_dataset or len(synthetic_dataset) == 0:
            raise HTTPException(status_code=500, detail="Failed to generate dataset for Ragas.")

        # 3. Run Ragas evaluation
        # This call might take some time depending on the dataset size and metrics.
        # Consider making this a background task for larger evaluations in a production system.
        print(f"Running Ragas evaluation on {len(synthetic_dataset)} samples...")
        evaluation_result = await run_ragas_evaluation(synthetic_dataset)

        if not evaluation_result:
            raise HTTPException(status_code=500, detail="Ragas evaluation failed or returned no result.")
        
        # Ragas result object might be complex. Convert to dict for JSON response.
        # The result object from ragas.evaluate is typically a dictionary-like object or a class instance.
        # If it's a Ragas `Result` object, it can be cast to a dict.
        result_dict = {}
        if hasattr(evaluation_result, 'to_dict'):
            result_dict = evaluation_result.to_dict()
        elif isinstance(evaluation_result, dict):
            result_dict = evaluation_result
        else:
            # Fallback for other types: convert scores if possible
            # Ragas results are often like {'metric1': score1, 'metric2': score2}
            try:
                # If it's not a dict but has items() like a Ragas Results object
                if hasattr(evaluation_result, 'items'):
                    result_dict = {k: v for k, v in evaluation_result.items()}
                else: # Last resort string conversion
                    result_dict = {"data": str(evaluation_result)}

            except Exception as conversion_e:
                result_dict = {"error": "Evaluation result format not recognized for direct JSON conversion.", "details": str(conversion_e)}
                print(f"Unrecognized Ragas result format: {type(evaluation_result)}, {str(conversion_e)}")


        return {
            "message": "RAG evaluation completed.",
            "dataset_size": len(synthetic_dataset),
            "evaluation_scores": result_dict
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        import traceback
        print(f"Error during RAG evaluation endpoint: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"An error occurred during RAG evaluation: {str(e)}")


# --- Inspection Endpoints ---
@app.get("/view_vectors/{doc_id}") # Shows ingestion's vector store
async def view_vectors_endpoint(doc_id: str):
    if doc_id not in document_vectors["sparse"] and doc_id not in document_vectors["dense"]:
        raise HTTPException(status_code=404, detail=f"Doc ID '{doc_id}' not found in ingestion.vector_generation's document_vectors.")
    
    return {
        "doc_id": doc_id,
        "source": "Data from ingestion.vector_generation.document_vectors",
        "has_sparse_vector": doc_id in document_vectors["sparse"],
        "sparse_vector_preview": str(document_vectors["sparse"].get(doc_id))[:200] + "..." if document_vectors["sparse"].get(doc_id) is not None else "N/A",
        "has_dense_vector": doc_id in document_vectors["dense"],
        "dense_vector_preview": str(document_vectors["dense"].get(doc_id)[:5]) + "..." if document_vectors["dense"].get(doc_id) is not None else "N/A"
    }

@app.get("/view_kg/{doc_id}") # Shows ingestion's KG store
async def view_kg_endpoint(doc_id: str):
    if doc_id not in document_kgs_json: # from kg_creation
        raise HTTPException(status_code=404, detail=f"Doc ID '{doc_id}' not found in ingestion.kg_creation's document_kgs_json.")
    
    return {
        "doc_id": doc_id,
        "source": "Data from ingestion.kg_creation.document_kgs_json",
        "kg_triplets_count": len(document_kgs_json.get(doc_id, [])),
        "kg_triplets_preview": document_kgs_json.get(doc_id, [])[:2] # Show first 2
    }

@app.get("/view_graph_mock_data/{doc_id}")
async def view_graph_mock_data_endpoint(doc_id: str):
    from core.graph import document_texts as graph_doc_texts, \
                           document_vectors as graph_doc_vectors, \
                           document_kgs_json as graph_doc_kgs
                           
    if doc_id not in graph_doc_texts: # Check against graph's text store as primary reference
        raise HTTPException(status_code=404, detail=f"Document ID '{doc_id}' not found in core.graph's mock data stores (checked document_texts).")
        
    return {
        "doc_id": doc_id,
        "source": "Data from core.graph.py mock data stores",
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
