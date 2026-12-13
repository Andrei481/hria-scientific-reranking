from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from typing import List, Dict, Any, Optional, Union
from tqdm import tqdm
import time

def llm_chat(
    inputs: List[str],
    llm=None,
    tokenizer=None,
    llm_name: str = "Qwen/Qwen3-8B",
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    repetition_penalty: float = 1.00,
    max_tokens: int = 128,
    batch_size: int = 64,
    system_prompt: str = "You are a helpful assistant.",
    offline: bool = False,
    show_progress: bool = True,
    seed: Optional[int] = None,
    thinking: bool = False,
    **params
) -> List[str]:
    """
    Generate responses for a list of prompts using the specified LLM.
    
    Args:
        inputs: List of prompt strings to generate responses for
        llm: Pre-loaded LLM instance (optional)
        tokenizer: Pre-loaded tokenizer instance (optional)
        llm_name: Name or path of the LLM to use (used only if llm/tokenizer not provided)
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        repetition_penalty: Penalty for repetition
        max_tokens: Maximum number of tokens to generate
        batch_size: Batch size for generation
        system_prompt: System prompt to use for all generations
        offline: Whether to use offline mode (True) or online mode (False)
        show_progress: Whether to show progress bars during processing
        seed: Random seed for generation (for reproducibility)
        **params: Additional parameters to pass to the online LLM
        
    Returns:
        List of generated text responses corresponding to each input prompt
    """
    if thinking:
        print("Note: Thinking is only supported for Qwen3-8B, if you are using a different model, thinking will be useless.")
        time.sleep(5)
    
    if not offline:
        # Import here to avoid circular imports
        from src.api.llm_online.io import llm_chat as llm_chat_online
        return llm_chat_online(model_name=llm_name, inputs=inputs, temperature=temperature, seed=seed, **params)
    
    # Initialize the tokenizer and model if not provided
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(llm_name)
    if llm is None:
        llm = LLM(model=llm_name)
    
    # Set up sampling parameters
    sampling_params_kwargs = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "max_tokens": max_tokens
    }
    
    # Add seed if provided
    if seed is not None:
        sampling_params_kwargs["seed"] = seed
    
    sampling_params = SamplingParams(**sampling_params_kwargs)
    
    # Prepare prompts with chat template
    formatted_prompts = []
    
    # Use tqdm for formatting prompts if show_progress is True
    prompt_iterator = tqdm(inputs, desc="Formatting prompts") if show_progress else inputs
    
    for prompt in prompt_iterator:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt + " \\no_think" if ((not thinking) and (llm_name == "Qwen/Qwen3-8B")) else prompt}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        formatted_prompts.append(text)
    
    # Generate outputs in batches
    all_results = []
    
    # Calculate number of batches for progress bar
    num_batches = (len(formatted_prompts) + batch_size - 1) // batch_size
    
    # Use tqdm for batch processing if show_progress is True
    batch_iterator = tqdm(range(0, len(formatted_prompts), batch_size), 
                          desc="Processing batches", 
                          total=num_batches) if show_progress else range(0, len(formatted_prompts), batch_size)
    
    for i in batch_iterator:
        batch = formatted_prompts[i:i+batch_size]
        outputs = llm.generate(batch, sampling_params)
        
        # Extract generated text
        for output in outputs:
            generated_text = output.outputs[0].text
            # if there is <think> and </think> in the results, remove them and the content between them
            if "<think>" in generated_text and "</think>" in generated_text:
                generated_text = generated_text.split("</think>")[1]
            all_results.append(generated_text)
    
    return all_results


# Example usage
if __name__ == "__main__":
    # Load model and tokenizer once
    
    # model_name = "Qwen/Qwen3-8B"
    # model_name = "liuwenhan/RankMistral100"
    # model_name = "castorini/rank_zephyr_7b_v1_full"
    model_name = "castorini/rank_vicuna_7b_v1"
    
    tokenizer = AutoTokenizer.from_pretrained("castorini/rank_zephyr_7b_v1_full")
    llm = LLM(model=model_name)
    
    # Simple single prompt example
    prompt = "Tell me something about large language models. "
    results = llm_chat([prompt], llm=llm, tokenizer=tokenizer, offline=True, system_prompt='You are a helpful AI assistant.')
    print(f"Prompt: {prompt}")
    print(f"Response: {results[0]}")
    print("-" * 50)
    
    # # Batch processing example
    # test_prompts = [
    #     "What is the capital of France?",
    #     "Explain quantum computing in simple terms.",
    #     "Write a short poem about artificial intelligence."
    # ]
    
    # results = llm_chat(
    #     inputs=test_prompts,
    #     llm=llm,
    #     tokenizer=tokenizer,
    #     temperature=0.8,
    #     top_p=0.9,
    #     max_tokens=256,
    #     batch_size=3,
    #     offline=True,
    #     show_progress=True,
    #     seed=42  # Adding a seed for reproducibility
    # )
    
    # for prompt, result in zip(test_prompts, results):
    #     print(f"Prompt: {prompt}")
    #     print(f"Response: {result}")
    #     print("-" * 50)