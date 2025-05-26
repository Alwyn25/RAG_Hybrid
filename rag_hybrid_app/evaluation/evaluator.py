import os
import asyncio # For async generation if needed
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
    # answer_correctness, # Requires ground_truth
    # answer_similarity # Requires ground_truth
)
# To use our mock LLM for Ragas, we might need to configure Ragas's llm provider.
# This can be complex. For now, we'll assume Ragas might try to use OpenAI by default
# and will mock the metrics' LLM calls if direct injection is too involved for this step.
# Or, we rely on the user having OPENAI_API_KEY set for Ragas's own OpenAI calls.

# Let's try to set Ragas to use a mock LLM. This is an advanced Ragas usage.
# Ragas typically uses LiteLLM to interact with different models.
# We'll attempt to mock at a higher level for the 'evaluate' call if needed,
# or use metrics that don't require an LLM if 'ground_truth' is provided.

from langchain_openai import ChatOpenAI # Ragas uses langchain models

# If OPENAI_API_KEY is set, Ragas will use it. Otherwise, it might fail for LLM-based metrics.
# We will try to make faithfulness work with a mock.
# For other LLM-based metrics, they might require actual API keys.

# Mocking the Langchain LLM that Ragas uses internally for specific metrics like faithfulness
class MockRagasLangchainLLM(ChatOpenAI):
    def __init__(self, *args, **kwargs):
        # Ensure api_key is provided to avoid base class validation error, even if it's a mock key
        super().__init__(api_key="mock_key_for_ragas_llm", *args, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # Simulate LLM response for faithfulness style checks
        # This is highly simplified. Faithfulness checks involve asking if statements in the answer
        # are supported by the context.
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_core.messages import AIMessage

        # Example: System prompt for faithfulness is often "Is the following statement supported by the text?"
        # User prompt: "Statement: <statement from answer> Text: <context>"
        # Mocked response: "Yes" or "No"
        
        # This mock needs to be more sophisticated to truly mock faithfulness.
        # For now, let's assume it always says "yes" (fully faithful).
        # A more complex mock would parse messages[0].content to simulate logic.
        
        # Simplified mock: assume the response structure Ragas expects.
        # This is a very rough approximation of what faithfulness_llm would do.
        mock_response_content = "YES. The statement is supported by the context."
        if "Context:" in messages[0].content and "Statement:" in messages[0].content:
            # This is likely a faithfulness check
            if "not supported" in messages[0].content.lower(): # A very naive check for negative example
                 mock_response_content = "NO. The statement is not supported by the context."
        
        generation = ChatGeneration(message=AIMessage(content=mock_response_content))
        return ChatResult(generations=[generation])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # Sync version
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_core.messages import AIMessage
        mock_response_content = "YES. The statement is supported by the context."
        if "Context:" in messages[0].content and "Statement:" in messages[0].content:
             if "not supported" in messages[0].content.lower():
                 mock_response_content = "NO. The statement is not supported by context."

        generation = ChatGeneration(message=AIMessage(content=mock_response_content))
        return ChatResult(generations=[generation])

# Attempt to configure Ragas to use this mock LLM for faithfulness
# Note: Ragas metrics can be initialized with specific LLMs.
# We will try to pass it during the evaluate call or by setting it on the metric itself.
mock_llm_for_ragas = MockRagasLangchainLLM(model_name="gpt-3.5-turbo", temperature=0)

# Update the faithfulness metric to use the mock LLM
faithfulness.llm = mock_llm_for_ragas
# For other LLM-based metrics like answer_relevancy, they also have an 'llm' attribute.
answer_relevancy.llm = mock_llm_for_ragas 
# Context_recall and context_precision might also use LLMs depending on configuration.
# For now, we'll focus on faithfulness and answer_relevancy for LLM mocking.

async def generate_synthetic_ragas_dataset(sample_data_from_graph_output: list):
    '''
    Generates a synthetic dataset for Ragas evaluation based on the output of our RAG graph.
    Our graph's output (final_state) for a query gives us:
    - query
    - answer
    - aggregated_context
    
    We need to add 'ground_truth' for some Ragas metrics.
    '''
    questions = []
    answers = []
    contexts = []
    ground_truths = [] # Placeholder, as generating actual ground truths is complex

    for item in sample_data_from_graph_output:
        questions.append(item["query"])
        answers.append(item["answer"])
        # Ragas expects contexts to be a list of strings (document snippets)
        # Our aggregated_context is a single string. We'll wrap it in a list.
        contexts.append([item.get("aggregated_context", "No context provided.")]) 
        
        # Generating ground truth is hard. For answer_correctness/similarity, it's needed.
        # For now, we'll create a mock ground_truth.
        # In a real scenario, these would be human-verified correct answers.
        ground_truths.append(f"This is a placeholder ground truth for the query: {item['query']}")

    dataset_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths # Note: Ragas uses 'ground_truth' (singular) for some metrics if available
                                      # and 'ground_truths' (plural) for others like answer_correctness (list of strings).
                                      # We'll use 'ground_truth' as a single string here.
    }
    
    hf_dataset = Dataset.from_dict(dataset_dict)
    print(f"Generated Ragas dataset with {len(hf_dataset)} samples.")
    return hf_dataset

async def run_ragas_evaluation(dataset: Dataset):
    print("Running Ragas evaluation...")
    
    # Define metrics
    # Answer correctness and similarity require ground_truth and potentially different LLM setup.
    # We will use metrics that can work with our mocked LLM or don't strictly need an LLM if ground_truth is absent.
    metrics_to_run = [
        faithfulness,       # Uses an LLM (mocked)
        answer_relevancy,   # Uses an LLM (mocked)
        context_recall,     # Can use LLM, may also work with sentence embeddings
        context_precision,  # Can use LLM, may also work with sentence embeddings
    ]
    
    # If OPENAI_API_KEY is not set, Ragas might print warnings or errors for LLM-dependent metrics
    # if our mocking isn't fully effective for all its internal calls.
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. Ragas LLM-based metrics might be limited or use fallbacks if mocking is not complete.")

    try:
        # Temporarily disable Ragas's internal OpenAI checks if possible, or ensure mocks are used.
        # For this subtask, we assume our Langchain LLM mock is picked up by the metrics.
        
        result = evaluate(
            dataset,
            metrics=metrics_to_run,
            # llm=mock_llm_for_ragas, # This would set a default LLM for all metrics if they don't have one
            # embeddings=None, # Specify embeddings if needed for certain metrics
            raise_exceptions=False # Continue evaluation even if a metric fails for a row
        )
        print("Ragas evaluation completed.")
        return result
    except Exception as e:
        print(f"Error during Ragas evaluation: {e}")
        # This might happen if Ragas tries to use OpenAI without a key and our mock isn't caught.
        return None

if __name__ == '__main__':
    # This is for testing the evaluator.py module directly.
    # 1. Create some mock data similar to what our RAG graph would output
    mock_graph_outputs = [
        {
            "query": "What is LangGraph?",
            "answer": "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
            "aggregated_context": "LangGraph helps build stateful, multi-actor applications with LLMs, using an agent-like paradigm. It is part of the LangChain ecosystem."
        },
        {
            "query": "How does RAG work?",
            "answer": "Retrieval Augmented Generation (RAG) combines retrieval of relevant documents with language model generation to provide informed answers.",
            "aggregated_context": "RAG systems first retrieve documents from a corpus using the query. These documents are then used as context by a language model to generate an answer."
        }
    ]

    async def main_test():
        print("--- Generating Synthetic Ragas Dataset ---")
        dataset = await generate_synthetic_ragas_dataset(mock_graph_outputs)
        print(dataset[0]) # Print first sample

        print("\n--- Running Ragas Evaluation ---")
        # Ensure OPENAI_API_KEY is handled (e.g., by Ragas's default behavior or our mock)
        # If you have a real OpenAI key, set it as an environment variable.
        # If not, the mocked LLM for faithfulness and answer_relevancy should be used.
        # Other metrics might still try to use OpenAI if not configured with a specific LLM.
        
        evaluation_results = await run_ragas_evaluation(dataset)

        if evaluation_results:
            print("\n--- Ragas Evaluation Results ---")
            print(evaluation_results)
            # Example: evaluation_results might look like:
            # {'ragas_score': 0.8, 'faithfulness': 0.9, 'answer_relevancy': 0.85, ...}
            # The exact structure depends on Ragas version and metrics used.
            
            # Convert to pandas DataFrame for easier viewing if you have pandas
            try:
                df = evaluation_results.to_pandas()
                print("\n--- Ragas Results (Pandas DataFrame) ---")
                print(df.head())
            except ImportError:
                print("Pandas not installed, skipping DataFrame conversion of Ragas results.")
            except AttributeError: # if evaluation_results is not a Ragas results object with to_pandas()
                 print("Result object does not have to_pandas() method.")


    asyncio.run(main_test())
