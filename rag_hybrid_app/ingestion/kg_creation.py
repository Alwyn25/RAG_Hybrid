import json
import os
from openai import OpenAI # Will use the same mock as in vector_generation for now
from neo4j import GraphDatabase, basic_auth
from ..ingestion.vector_generation import MockOpenAIClient # Reuse the mock client

# Neo4j connection details (placeholders - user should configure these)
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "password")

# In-memory storage for KGs (doc_id -> list of relationships)
document_kgs_json = {}

# Use the mock client for OpenAI calls, consistent with vector_generation.py
# In a real setup, ensure OPENAI_API_KEY is correctly set for actual calls.
client = MockOpenAIClient()

class Neo4jKGStore:
    def __init__(self, uri, user, password):
        self._driver = None
        try:
            self._driver = GraphDatabase.driver(uri, auth=basic_auth(user, password))
            self._driver.verify_connectivity()
            print("Neo4j connection successful.")
        except Exception as e:
            print(f"Failed to connect to Neo4j: {e}. KG storage in Neo4j will be unavailable.")
            print("Please ensure Neo4j is running and credentials are correct.")
            self._driver = None # Ensure driver is None if connection fails

    def close(self):
        if self._driver is not None:
            self._driver.close()

    def add_entity(self, tx, entity_name, entity_type="Unknown"):
        query = (
            "MERGE (e:Entity {name: $entity_name}) "
            "ON CREATE SET e.type = $entity_type "
            "RETURN e"
        )
        result = tx.run(query, entity_name=entity_name, entity_type=entity_type)
        return result.single()[0]

    def add_relationship(self, tx, source_entity_name, target_entity_name, relationship_type):
        query = (
            "MATCH (source:Entity {name: $source_entity_name}) "
            "MATCH (target:Entity {name: $target_entity_name}) "
            "MERGE (source)-[r_type:`" + relationship_type.replace(" ", "_").upper() + "`]->(target) "
            "RETURN type(r_type)"
        )
        result = tx.run(query, source_entity_name=source_entity_name, target_entity_name=target_entity_name)
        return result.single()[0] if result.single() else None
        
    def store_triplets(self, triplets):
        if not self._driver:
            print("Neo4j driver not available. Skipping storage.")
            return 0, 0 # entities_added, relationships_added
            
        entities_added = 0
        relationships_added = 0
        with self._driver.session() as session:
            for triplet in triplets:
                try:
                    source_name = triplet.get("source", {}).get("name")
                    source_type = triplet.get("source", {}).get("type", "Unknown")
                    target_name = triplet.get("target", {}).get("name")
                    target_type = triplet.get("target", {}).get("type", "Unknown")
                    relationship = triplet.get("relationship")

                    if not all([source_name, target_name, relationship]):
                        print(f"Skipping invalid triplet: {triplet}")
                        continue

                    # Using a single transaction for each triplet for simplicity here.
                    # For bulk loads, consider batching operations within a transaction.
                    tx = session.begin_transaction()
                    try:
                        self.add_entity(tx, source_name, source_type)
                        entities_added +=1 # Count potential merge/create
                        self.add_entity(tx, target_name, target_type)
                        entities_added +=1 # Count potential merge/create
                        
                        rel = self.add_relationship(tx, source_name, target_name, relationship)
                        if rel:
                            relationships_added += 1
                        tx.commit()
                    except Exception as e_tx:
                        print(f"Error during Neo4j transaction for triplet {triplet}: {e_tx}")
                        if tx:
                            tx.rollback()
                except Exception as e_triplet:
                    print(f"Error processing triplet {triplet}: {e_triplet}")
        return entities_added, relationships_added


# Initialize Neo4j store globally or pass as dependency
# For this subtask, it will attempt to initialize on module load.
neo4j_store = Neo4jKGStore(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)


def extract_entities_relationships_llm(text_content: str, doc_id: str):
    '''
    Extracts entities and relationships from text using an LLM (mocked).
    Returns a list of triplets and token usage.
    '''
    # This prompt is a placeholder. Real-world usage would require a more sophisticated prompt
    # and potentially few-shot examples.
    prompt = f'''
    Extract entities and their relationships from the following text.
    Return the output as a JSON list of triplets, where each triplet is an object
    with "source": {{"name": "entity_name", "type": "entity_type"}},
    "relationship": "RELATIONSHIP_TYPE",
    "target": {{"name": "entity_name", "type": "entity_type"}}.

    Example:
    Text: "Apple Inc. was founded by Steve Jobs. Apple is headquartered in Cupertino."
    Output:
    [
      {{
        "source": {{"name": "Steve Jobs", "type": "Person"}},
        "relationship": "FOUNDED",
        "target": {{"name": "Apple Inc.", "type": "Company"}}
      }},
      {{
        "source": {{"name": "Apple Inc.", "type": "Company"}},
        "relationship": "HEADQUARTERED_IN",
        "target": {{"name": "Cupertino", "type": "Location"}}
      }}
    ]

    Text to process:
    {text_content}
    '''
    
    # Mocked LLM response
    mock_triplets = [
        {
            "source": {"name": "Entity A from " + doc_id, "type": "Concept"},
            "relationship": "IS_RELATED_TO",
            "target": {"name": "Entity B from " + doc_id, "type": "Concept"}
        }
    ]
    mock_tokens_used = len(prompt) // 4 # Rough approximation

    try:
        # In a real scenario, you would parse the LLM's response string (JSON)
        # response = client.chat.completions.create(
        #     model="gpt-3.5-turbo", # or another capable model
        #     messages=[{"role": "system", "content": "You are a helpful assistant that extracts knowledge graph triplets."},
        #               {"role": "user", "content": prompt}],
        #     response_format={"type": "json_object"} # if using newer models supporting JSON mode
        # )
        # extracted_json_string = response.choices[0].message.content
        # triplets = json.loads(extracted_json_string)
        # tokens_used = response.usage.total_tokens
        
        # Using mock data for this subtask
        triplets = mock_triplets 
        tokens_used = mock_tokens_used
        
        return triplets, tokens_used
    except Exception as e:
        print(f"Error extracting KG with LLM for {doc_id}: {e}")
        return [], 0


def create_knowledge_graph_for_document(doc_id: str, text_content: str, store_in_neo4j=True, save_as_json=True):
    if not text_content.strip():
        print(f"Skipping KG creation for empty document: {doc_id}")
        return None, 0, 0, 0 # triplets, llm_tokens, entities_added, relationships_added

    triplets, llm_tokens_used = extract_entities_relationships_llm(text_content, doc_id)

    if not triplets:
        print(f"No triplets extracted for {doc_id}.")
        return [], llm_tokens_used, 0, 0

    entities_added_neo4j = 0
    relationships_added_neo4j = 0

    if store_in_neo4j and neo4j_store._driver: # Check if driver is available
        print(f"Storing {len(triplets)} triplets in Neo4j for {doc_id}...")
        entities_added_neo4j, relationships_added_neo4j = neo4j_store.store_triplets(triplets)
        print(f"Neo4j: Added/Merged {entities_added_neo4j} entities, {relationships_added_neo4j} relationships for {doc_id}.")
    elif store_in_neo4j and not neo4j_store._driver:
        print(f"Neo4j storage requested for {doc_id} but connection is not available.")


    if save_as_json:
        document_kgs_json[doc_id] = triplets
        # In a real app, save to data/doc_id_kg.json
        # For now, it's stored in the in-memory dict `document_kgs_json`
        # os.makedirs("rag_hybrid_app/data", exist_ok=True)
        # with open(f"rag_hybrid_app/data/{doc_id}_kg.json", "w") as f:
        #     json.dump(triplets, f, indent=2)
        print(f"KG for {doc_id} stored in JSON format (in-memory).")

    return triplets, llm_tokens_used, entities_added_neo4j, relationships_added_neo4j

if __name__ == '__main__':
    # Example Usage (for testing this module directly)
    sample_doc_id_kg = "docKG123"
    sample_text_kg = "Tesla Inc. is an American automotive and clean energy company based in Austin, Texas. Elon Musk is the CEO of Tesla."

    print(f"Creating knowledge graph for {sample_doc_id_kg}...")
    
    # This will print Neo4j connection status.
    # If Neo4j is not running, it will show a failure message but proceed with mock LLM.
    
    extracted_triplets, tokens, ent_added, rel_added = create_knowledge_graph_for_document(
        sample_doc_id_kg, 
        sample_text_kg,
        store_in_neo4j=True, # Set to False if you don't have Neo4j running
        save_as_json=True
    )

    if extracted_triplets:
        print(f"\nKG generation for {sample_doc_id_kg} summary:")
        print(f"LLM Tokens used for extraction: {tokens}")
        print(f"Extracted Triplets ({len(extracted_triplets)}):")
        for t in extracted_triplets:
            print(f"  - {t}")
        if neo4j_store._driver: # Check if connection was attempted and possibly successful
             print(f"Neo4j: Entities added/merged: {ent_added}, Relationships added/merged: {rel_added}")
        else:
            print("Neo4j storage was skipped or failed.")
        if sample_doc_id_kg in document_kgs_json:
            print(f"JSON KG preview (in-memory): {document_kgs_json[sample_doc_id_kg][:1]}")

    # Test with empty content
    print("\nCreating knowledge graph for empty document...")
    create_knowledge_graph_for_document("docKG_empty", "", store_in_neo4j=False, save_as_json=True)
    
    # Close Neo4j connection when module is done if it was opened (mainly for direct script run)
    if neo4j_store:
        neo4j_store.close()
