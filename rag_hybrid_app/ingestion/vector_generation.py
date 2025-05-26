from sklearn.feature_extraction.text import TfidfVectorizer
from openai import OpenAI
import os
import numpy as np

# Placeholder for API key management. In a real app, use environment variables or a config file.
# Ensure your OPENAI_API_KEY is set in your environment.
# client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
# For now, we will mock the OpenAI client for the subtask to avoid API key issues.
# The actual client initialization will be handled later or assumed to be configured in the environment.

class MockOpenAIClient:
    def __init__(self, api_key=None):
        if api_key is None:
            # Fallback to environment variable if not provided,
            # though for this mock, it's not strictly necessary.
            api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key and os.environ.get("OPENAI_API_KEY") is None:
            print("Warning: OPENAI_API_KEY not found. Using dummy embeddings.")


    class MockEmbeddings:
        class MockEmbeddingData:
            def __init__(self, embedding):
                self.embedding = embedding
        
        class MockUsage:
            def __init__(self, prompt_tokens, total_tokens):
                self.prompt_tokens = prompt_tokens
                self.total_tokens = total_tokens

        def create(self, input, model):
            # Return dummy embeddings of the correct dimension for ada-002 (1536)
            # and mock usage data.
            num_inputs = len(input) if isinstance(input, list) else 1
            dummy_embeddings = [MockOpenAIClient.MockEmbeddings.MockEmbeddingData(np.random.rand(1536).tolist()) for _ in range(num_inputs)]
            # Approximate token count: 1 token ~ 4 chars in English
            # This is a very rough approximation.
            prompt_tokens = sum(len(text) // 4 for text in (input if isinstance(input, list) else [input]))
            return MockOpenAIClient.MockEmbeddings.MockEmbeddingResponse(
                data=dummy_embeddings,
                model=model,
                usage=MockOpenAIClient.MockEmbeddings.MockUsage(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens) # input tokens = total tokens for embeddings
            )

    class MockEmbeddingResponse:
        def __init__(self, data, model, usage):
            self.data = data
            self.model = model
            self.usage = usage
            
    def __init__(self, api_key=None):
        self.embeddings = MockOpenAIClient.MockEmbeddings()

# Use the mock client for this subtask
client = MockOpenAIClient()


# In-memory storage for vectors (placeholders)
document_vectors = {
    "sparse": {}, # doc_id -> sparse_vector
    "dense": {}   # doc_id -> dense_vector
}

def generate_sparse_vectors(doc_id: str, text_content: str):
    '''
    Generates TF-IDF sparse vectors for the given text.
    For simplicity, fits the vectorizer on the current document only.
    In a real application, TF-IDF should be fit on a larger corpus.
    '''
    vectorizer = TfidfVectorizer()
    try:
        # TF-IDF expects a list of documents
        tfidf_matrix = vectorizer.fit_transform([text_content])
        # Storing the first document's vector (and only document in this case)
        document_vectors["sparse"][doc_id] = tfidf_matrix[0]
        return tfidf_matrix[0]
    except Exception as e:
        print(f"Error generating sparse vectors for {doc_id}: {e}")
        return None

def generate_dense_vectors(doc_id: str, text_content: str, model="text-embedding-ada-002"):
    '''
    Generates dense vectors using OpenAI's API.
    '''
    try:
        # OpenAI API expects a string or list of strings as input.
        # Ensure text_content is not empty, as OpenAI API will error.
        if not text_content.strip():
            print(f"Warning: Empty content for doc_id {doc_id}. Skipping dense vector generation.")
            return None
            
        response = client.embeddings.create(input=[text_content.strip()], model=model)
        embedding = response.data[0].embedding
        document_vectors["dense"][doc_id] = embedding
        # Also return token usage for this operation
        return embedding, response.usage.total_tokens
    except Exception as e:
        print(f"Error generating dense vectors for {doc_id} with model {model}: {e}")
        # Check if it's an API key error specifically, though the mock shouldn't cause this.
        if "OPENAI_API_KEY" in str(e).upper():
             print("Please ensure your OPENAI_API_KEY environment variable is set correctly.")
        return None, 0

if __name__ == '__main__':
    # Example Usage (for testing this module directly)
    sample_doc_id = "doc123"
    sample_text = "This is a sample document for testing vector generation. It mentions apples and oranges."

    print(f"Generating sparse vectors for {sample_doc_id}...")
    sparse_vec = generate_sparse_vectors(sample_doc_id, sample_text)
    if sparse_vec is not None:
        print(f"Sparse vector generated (shape: {sparse_vec.shape}):\n{sparse_vec}")
        print(f"Stored sparse vector: {document_vectors['sparse'].get(sample_doc_id)}")

    print("\nGenerating dense vectors for {sample_doc_id}...")
    # Ensure OPENAI_API_KEY is set in your environment if not using the mock exclusively
    if not os.environ.get("OPENAI_API_KEY"):
        print("INFO: OPENAI_API_KEY not set, dense vector generation will use mocked client if not set up for real calls.")
    
    dense_vec, tokens_used = generate_dense_vectors(sample_doc_id, sample_text)
    if dense_vec is not None:
        print(f"Dense vector generated (first 5 dims: {dense_vec[:5]}...). Tokens used: {tokens_used}")
        print(f"Stored dense vector (first 5 dims): {document_vectors['dense'].get(sample_doc_id)[:5]}...")

    # Test with empty content
    sample_doc_id_empty = "doc_empty"
    empty_text = ""
    print(f"\nGenerating sparse vectors for {sample_doc_id_empty} (empty text)...")
    sparse_vec_empty = generate_sparse_vectors(sample_doc_id_empty, empty_text)
    if sparse_vec_empty is not None:
         print(f"Sparse vector for empty text (shape: {sparse_vec_empty.shape}):\n{sparse_vec_empty}")

    print(f"\nGenerating dense vectors for {sample_doc_id_empty} (empty text)...")
    dense_vec_empty, tokens_empty = generate_dense_vectors(sample_doc_id_empty, empty_text)
    if dense_vec_empty is not None:
        print(f"Dense vector for empty text generated (first 5 dims: {dense_vec_empty[:5]}...). Tokens used: {tokens_empty}")
    else:
        print("Dense vector generation skipped for empty text as expected.")
