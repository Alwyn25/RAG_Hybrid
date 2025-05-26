from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Optional, Dict, Any
import json 
import numpy as np 
from sklearn.metrics.pairwise import cosine_similarity 
import tiktoken # Import tiktoken

# --- Mock In-Memory Stores (as before) ---
document_vectors = {
    "sparse": {}, "dense": {}
}
document_texts = {}
document_kgs_json = {}

# Populate with some dummy data for demonstration if running standalone
if not document_vectors["dense"]: 
    dummy_doc_id = "sample_doc_1.pdf"
    document_texts[dummy_doc_id] = "This is a sample document about LangGraph and agents. LangGraph helps build stateful, multi-actor applications with LLMs."
    document_vectors["sparse"][dummy_doc_id] = {"langgraph": 0.5, "agents": 0.3, "llms": 0.2} 
    document_vectors["dense"][dummy_doc_id] = np.random.rand(1536).astype(np.float32)
    document_kgs_json[dummy_doc_id] = [
        {"source": {"name": "LangGraph", "type": "Software"}, "relationship": "HELPS_BUILD", "target": {"name": "Multi-actor Applications", "type": "Concept"}},
        {"source": {"name": "LangGraph", "type": "Software"}, "relationship": "WORKS_WITH", "target": {"name": "LLMs", "type": "Technology"}}
    ]
    dummy_doc_id_2 = "another_doc.txt"
    document_texts[dummy_doc_id_2] = "Another document discussing retrieval augmented generation."
    document_vectors["sparse"][dummy_doc_id_2] = {"retrieval": 0.6, "augmented": 0.4, "generation": 0.5}
    document_vectors["dense"][dummy_doc_id_2] = np.random.rand(1536).astype(np.float32)
    document_kgs_json[dummy_doc_id_2] = []


# --- State Definition (remains the same) ---
class HybridRAGState(TypedDict):
    query: str
    doc_id: Optional[str] 
    sparse_retrieved_docs: Optional[List[Dict[str, Any]]] 
    dense_retrieved_docs: Optional[List[Dict[str, Any]]]  
    kg_retrieved_info: Optional[List[Dict[str, Any]]]     
    aggregated_context: Optional[str]
    answer: Optional[str]
    llm_input_tokens: int
    llm_output_tokens: int
    error_message: Optional[str]

# --- Tiktoken Encoder ---
# Load the cl100k_base encoding, common for OpenAI models like gpt-3.5-turbo and gpt-4
try:
    tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception as e:
    print(f"Warning: Could not load tiktoken encoder 'cl100k_base'. Falling back to len()/4. Error: {e}")
    tokenizer = None

def count_tokens(text: str) -> int:
    if tokenizer:
        return len(tokenizer.encode(text))
    return len(text) // 4 # Fallback approximation


# --- Node Implementations (Sparse, Dense, KG, Aggregator remain the same as per Turn 11 / Step 6) ---

def query_analyzer_node(state: HybridRAGState):
    print("--- (Node) Query Analyzer ---")
    query = state.get('query')
    print(f"Analyzing query: {query}")
    return {"error_message": None}

def sparse_retriever_node(state: HybridRAGState):
    print("--- (Node) Sparse Retriever ---")
    query = state.get('query', '').lower()
    print(f"Retrieving documents for query '{query}' using sparse vectors...")
    retrieved_docs = []
    query_terms = set(query.split())
    for doc_id, term_freqs in document_vectors["sparse"].items():
        score = 0
        matched_terms = []
        for term in query_terms:
            if term in term_freqs:
                score += term_freqs[term]
                matched_terms.append(term)
        if score > 0:
            retrieved_docs.append({
                "doc_id": doc_id, "content": document_texts.get(doc_id, ""), "score": score, "matched_terms": list(matched_terms)
            })
    retrieved_docs.sort(key=lambda x: x["score"], reverse=True)
    print(f"Sparse retrieval found {len(retrieved_docs)} documents.")
    return {"sparse_retrieved_docs": retrieved_docs[:3], "error_message": None}

def dense_retriever_node(state: HybridRAGState):
    print("--- (Node) Dense Retriever ---")
    query = state.get('query')
    print(f"Retrieving documents for query '{query}' using dense vectors...")
    query_vector = np.random.rand(1536).astype(np.float32) 
    retrieved_docs = []
    if not document_vectors["dense"]:
        print("No dense vectors available in the mock store.")
        return {"dense_retrieved_docs": [], "error_message": "No dense vectors loaded."}
    for doc_id, doc_vector_np in document_vectors["dense"].items():
        if doc_vector_np is None or query_vector is None: continue
        similarity = cosine_similarity(query_vector.reshape(1, -1), doc_vector_np.reshape(1, -1))[0][0]
        if similarity > 0.1: 
            retrieved_docs.append({
                "doc_id": doc_id, "content": document_texts.get(doc_id, ""), "score": float(similarity)
            })
    retrieved_docs.sort(key=lambda x: x["score"], reverse=True)
    print(f"Dense retrieval found {len(retrieved_docs)} documents.")
    return {"dense_retrieved_docs": retrieved_docs[:3], "error_message": None}

def kg_retriever_node(state: HybridRAGState):
    print("--- (Node) KG Retriever ---")
    query = state.get('query', '').lower()
    print(f"Retrieving info from KG for query '{query}'...")
    retrieved_info = []
    query_terms = set(query.split())
    for doc_id, triplets in document_kgs_json.items():
        doc_matches = []
        for triplet in triplets:
            triplet_str = f"{triplet['source']['name']} {triplet['relationship']} {triplet['target']['name']}".lower()
            if any(term in triplet_str for term in query_terms):
                doc_matches.append({"triplet": triplet, "doc_id": doc_id, "reason": "Matched query term."})
        if doc_matches:
            retrieved_info.extend(doc_matches)
    print(f"KG retrieval found {len(retrieved_info)} items.")
    return {"kg_retrieved_info": retrieved_info[:5], "error_message": None}

def aggregator_node(state: HybridRAGState):
    print("--- (Node) Aggregator ---")
    sparse_docs = state.get('sparse_retrieved_docs', [])
    dense_docs = state.get('dense_retrieved_docs', [])
    kg_items = state.get('kg_retrieved_info', [])
    print(f"Aggregating results: {len(sparse_docs)} sparse, {len(dense_docs)} dense, {len(kg_items)} KG items.")
    all_content = {}
    for doc in sparse_docs + dense_docs:
        doc_id = doc['doc_id']
        if doc_id not in all_content or doc.get('score', 0) > all_content[doc_id].get('score', 0):
            all_content[doc_id] = {"content": doc['content'], "score": doc.get('score', 0), "source": "sparse/dense"}
    sorted_docs = sorted(all_content.values(), key=lambda x: x['score'], reverse=True)
    context_parts = [item['content'] for item in sorted_docs[:3]]
    if kg_items:
        kg_context_str = "\n".join([
            f"KG insight for '{item['triplet']['source']['name']}': It {item['triplet']['relationship']} {item['triplet']['target']['name']} (Doc: {item['doc_id']})" 
            for item in kg_items[:2]
        ])
        context_parts.append(f"Relevant Knowledge Graph Information:\n{kg_context_str}")
    aggregated_context = "\n\n---\n\n".join(context_parts)
    if not aggregated_context: aggregated_context = "No relevant information found."
    print(f"Aggregated Context Preview: {aggregated_context[:300]}...")
    return {"aggregated_context": aggregated_context, "error_message": None}

# --- Answer Generator (Updated with Tiktoken) ---
class SimpleMockLLMWithTokenCounting:
    def __init__(self):
        pass # No actual LLM client needed for this mock

    def generate_answer(self, query: str, context: str):
        # Construct the prompt as an LLM would see it
        prompt = f"Based on the following context, please answer the query.\n\nContext:\n{context}\n\nQuery: {query}\n\nAnswer:"
        
        # Simulate LLM generating an answer
        if "no relevant information found" in context.lower() or not context.strip() :
            mock_answer_text = f"I could not find specific information for '{query}' based on the provided documents."
        else:
            mock_answer_text = f"Based on the retrieved context, the answer to '{query}' is that LangGraph is a useful library for building complex agentic applications." # Example answer
        
        # Use tiktoken to count tokens
        input_tokens = count_tokens(prompt)
        output_tokens = count_tokens(mock_answer_text)
        
        return mock_answer_text, input_tokens, output_tokens

mock_llm_for_answer_gen = SimpleMockLLMWithTokenCounting()

def answer_generator_node(state: HybridRAGState):
    print("--- (Node) Answer Generator ---")
    query = state.get('query')
    context = state.get('aggregated_context', "No context available.")
    
    print(f"Generating answer for query '{query}' using tiktoken for counting...")
    
    # Use the mock LLM which now internally uses tiktoken via count_tokens
    final_answer, input_tokens, output_tokens = mock_llm_for_answer_gen.generate_answer(query, context)
    
    print(f"Generated Answer: {final_answer}")
    print(f"LLM Tokens (tiktoken): Input={input_tokens}, Output={output_tokens}")
    
    return {
        "answer": final_answer,
        "llm_input_tokens": input_tokens,
        "llm_output_tokens": output_tokens,
        "error_message": None
    }

def error_handler_node(state: HybridRAGState):
    print("--- (Node) Error Handler ---")
    error = state.get("error_message", "Unknown error")
    print(f"An error occurred in the graph: {error}")
    final_answer = f"I'm sorry, but an error occurred: {error}."
    # Calculate tokens for the error message itself if it were an LLM response
    output_tokens = count_tokens(final_answer)
    return {"answer": final_answer, "llm_input_tokens": 0, "llm_output_tokens": output_tokens}


# --- Graph Definition (remains the same) ---
def build_graph():
    workflow = StateGraph(HybridRAGState)
    workflow.add_node("query_analyzer", query_analyzer_node)
    workflow.add_node("sparse_retriever", sparse_retriever_node)
    workflow.add_node("dense_retriever", dense_retriever_node)
    workflow.add_node("kg_retriever", kg_retriever_node)
    workflow.add_node("aggregator", aggregator_node)
    workflow.add_node("answer_generator", answer_generator_node)
    workflow.add_node("error_handler", error_handler_node)
    workflow.set_entry_point("query_analyzer")
    workflow.add_edge("query_analyzer", "sparse_retriever")
    workflow.add_edge("sparse_retriever", "dense_retriever") 
    workflow.add_edge("dense_retriever", "kg_retriever")
    workflow.add_edge("kg_retriever", "aggregator")
    workflow.add_edge("aggregator", "answer_generator")
    workflow.add_edge("answer_generator", END)
    workflow.add_edge("error_handler", END)
    app_graph = workflow.compile()
    return app_graph

if __name__ == '__main__':
    graph = build_graph()
    print("\n--- Running Graph with Tiktoken Counting in Answer Generator ---")
    inputs = {
        "query": "Tell me about LangGraph",
        "doc_id": None, 
        "llm_input_tokens": 0, # Will be overridden by answer_generator_node
        "llm_output_tokens": 0, # Will be overridden by answer_generator_node
        "error_message": None
    }
    
    for output_event in graph.stream(inputs):
        for key, value in output_event.items():
            print(f"--- Output from node '{key}' ---")
            # print(json.dumps(value, indent=2, default=str)) 
    
    print("\n--- Graph Execution Complete ---")
    final_state = graph.invoke(inputs)
    print("\n--- Final State (after invoke) ---")
    filtered_final_state = {
        k: (v[:200] + "..." if isinstance(v, str) and len(v) > 200 else v) 
        for k, v in final_state.items() 
        if k not in ['sparse_retrieved_docs', 'dense_retrieved_docs', 'kg_retrieved_info']
    }
    print(json.dumps(filtered_final_state, indent=2, default=str))
    print(f"Final token counts: Input={final_state['llm_input_tokens']}, Output={final_state['llm_output_tokens']}")
