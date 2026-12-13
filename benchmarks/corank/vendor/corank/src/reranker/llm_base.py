from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
from vllm import LLM
from transformers import AutoTokenizer
from src.api.llm_batched.constrained_beam_search import constrained_beam_search
from vllm.sampling_params import SamplingParams
import random
from collections import defaultdict

# Constants
PROMPT_DOC_INDEX = """You are an LLM reranker, an intelligent assistant that can rank passages based on their relevancy to the query.

I will provide you with {num} passages (either represented by full text, previous user query, keywords or structured analysis), each indicated by a numerical identifier [].

Rank the passages based on their relevance to the search query: {query}.

{passages}

Search Query: {query}.

Rank the {num} passages above based on their relevance to the search query. All the passages should be in descending order of relevance.

The output format should be [passage_id] > [passage_id] > ..., (If the full list is very long, generate at least 10) e.g., [4] > [2] > ... Only respond with the ranking results, do not say any word or explain."""

PROMPT_TITLE_INDEX = """You are an LLM reranker, an intelligent assistant that can rank passages based on their relevancy to the query.

I will provide you with {num} titles of passages.

Rank the titles based on their relevance to the search query: {query}.

{passages}

Search Query: {query}.

Rank the {num} titles above based on their relevance to the search query. All the titles should be included and listed using title names themselves, in descending order of relevance.

The output format should be "Title 1" > "Title 2" > "Title 3". Only respond with the ranking results, do not say any word or explain."""

def regularize_indices(indices: List[int], total_length: int) -> List[int]:
    """Regularize the output indices list.
    
    This function:
    1. Filters out indices that are out of range (0 to total_length-1)
    2. Removes duplicate indices, keeping only the first occurrence
    
    Args:
        indices: List of indices to regularize
        total_length: The maximum valid index value plus 1
        
    Returns:
        A regularized list of indices
    """
    seen = set()
    result = []
    
    for idx in indices:
        # Check if index is within valid range and not seen before
        if 0 <= idx < total_length and idx not in seen:
            seen.add(idx)
            result.append(idx)
            
    return result

def format_prompt(query: str, documents: List[str], num: int, prompt_template: str = PROMPT_DOC_INDEX) -> str:
    """Format the prompt for the LLM.
    
    Args:
        query: The search query
        documents: List of documents
        num: Number of documents
        prompt_template: The prompt template to use
        
    Returns:
        Formatted prompt string
    """
    passages = '\n'.join([f"[{i}] {p}" for i, p in enumerate(documents)])
    return prompt_template.format(num=num, query=query, passages=passages)


class BaseReranker(ABC):
    """Abstract base class for document reranking."""
    
    def __init__(self, llm: LLM, tokenizer: AutoTokenizer, random_seed: int=42, temperature: float = 0.0):
        self.llm = llm
        self.tokenizer = tokenizer
        self.random_seed = random_seed
        self.temperature = temperature
    
    @abstractmethod
    def rerank(self, query: str, documents: List[str], random_seed: int=42, temperature: float = None) -> List[int]:
        """Rerank documents based on their relevance to the query.
        
        Args:
            query: The search query
            documents: List of documents to rerank
            random_seed: Random seed for reproducibility
            temperature: Temperature for sampling (if None, use self.temperature)
            
        Returns:
            List of document indices in order of relevance
        """
        pass

class FullRankGenerativeReranker(BaseReranker):
    """Reranker that uses generative approach to rank documents."""
    
    def rerank(self, query: str, documents: List[str], random_seed: int=42, shuffle: int=None) -> List[int]:
        """Rerank documents based on their relevance to the query.
        
        Args:
            query: The search query
            documents: List of documents to rerank
            random_seed: Random seed for reproducibility
            shuffle: Number of shuffle iterations (None for no shuffle)
            
        Returns:
            List of document indices in order of relevance
        """
        if shuffle is None or shuffle <= 0:
            # Original behavior (no shuffle)
            return self._rerank_once(query, documents, random_seed)
        
        # Perform multiple shuffles and aggregate results
        all_rankings = []
        for i in range(shuffle):
            # Create a new seed for each shuffle
            shuffle_seed = random_seed + i if random_seed is not None else None
            # Shuffle and rerank
            shuffled_indices, shuffled_ranking = self._rerank_with_shuffle(query, documents, shuffle_seed)
            # Convert back to original indices
            original_ranking = [shuffled_indices[idx] for idx in shuffled_ranking]
            all_rankings.append(original_ranking)
        
        # Aggregate rankings
        final_ranking = self._aggregate_rankings(all_rankings, len(documents))
        return final_ranking
    
    def _rerank_once(self, query: str, documents: List[str], random_seed: int=42) -> List[int]:
        """Perform a single reranking pass without shuffling."""
        prompt = format_prompt(query, documents, len(documents))
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        try:
            generation_results = self.llm.generate(text, sampling_params=SamplingParams(max_tokens=512, seed=random_seed, temperature=self.temperature), use_tqdm=False)
            reranked_passages = generation_results[0].outputs[0].text.split(' > ')

            results = [int(p.strip('[]')) for p in reranked_passages if p.strip('[]')]
        except Exception as e:
            print(f"Error reranking passages: {e}")
            results = []
        
        return regularize_indices(results, len(documents))
    
    def _rerank_with_shuffle(self, query: str, documents: List[str], random_seed: int=42) -> Tuple[List[int], List[int]]:
        """Shuffle documents, perform reranking, and return mapping and results.
        
        Returns:
            tuple: (shuffle_mapping, ranking_result)
                - shuffle_mapping: Maps shuffled indices back to original indices
                - ranking_result: The reranking result based on shuffled documents
        """
        # Create mapping and shuffled documents
        doc_indices = list(range(len(documents)))
        if random_seed is not None:
            random.seed(random_seed)
        random.shuffle(doc_indices)
        
        # Create shuffled document list
        shuffled_documents = [documents[idx] for idx in doc_indices]
        
        # Perform ranking on shuffled documents
        prompt = format_prompt(query, shuffled_documents, len(shuffled_documents))
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        try:
            generation_results = self.llm.generate(text, sampling_params=SamplingParams(max_tokens=512, seed=random_seed, temperature=self.temperature), use_tqdm=False)
            reranked_passages = generation_results[0].outputs[0].text.split(' > ')

            results = [int(p.strip('[]')) for p in reranked_passages if p.strip('[]')]
            results = regularize_indices(results, len(shuffled_documents))
        except Exception as e:
            print(f"Error reranking passages: {e}")
            results = []
        
        return doc_indices, results
    
    def _aggregate_rankings(self, rankings: List[List[int]], total_docs: int) -> List[int]:
        """Aggregate multiple rankings using Borda count method.
        
        In Borda count, each candidate gets points based on their position in each ranking.
        If there are n candidates, the first place gets n-1 points, second gets n-2, etc.
        
        Args:
            rankings: List of ranked lists, each containing document indices
            total_docs: Total number of documents
            
        Returns:
            Aggregated ranking as a list of document indices
        """
        # Initialize scores for each document
        scores = defaultdict(int)
        
        # Calculate Borda scores for each document in each ranking
        for ranking in rankings:
            for position, doc_idx in enumerate(ranking):
                # Documents not in the ranking get 0 points
                # First place gets (total_docs-1) points, second gets (total_docs-2), etc.
                scores[doc_idx] += total_docs - 1 - position
        
        # Sort documents by their scores (highest to lowest)
        # If scores are tied, prefer lower document indices
        sorted_docs = sorted(range(total_docs), key=lambda x: (scores[x], -x), reverse=True)
        
        return sorted_docs

class IndexConstrainedReranker(BaseReranker):
    """Reranker that uses constrained beam search to rank documents."""
    
    def __init__(self, llm: LLM, tokenizer: AutoTokenizer, random_seed: int=42, temperature: float = 0.0):
        raise NotImplementedError("This reranker type is currently not available. Please use FullRankGenerativeReranker instead.")
    
    def rerank(self, query: str, documents: List[str], random_seed: int=42, batch_size: int = 32) -> List[int]:
        prompt = format_prompt(query, documents, len(documents))
        valid_strings = [f"{i}]" for i, _ in enumerate(documents)]
        try:
            confidence_results = constrained_beam_search(
                valid_strings=valid_strings,
                llm=self.llm,
                tokenizer=self.tokenizer,
                user_messages=[prompt],
                assistant_prefix_template=" [",
                beam_num=200,
                max_tokens=32,
                mute_logging=True,
                batch_size=batch_size,
            )

            results = [int(p[0].strip('[]')) for p in confidence_results[0] if p[0].strip('[]')]
        except Exception as e:
            print(f"Error reranking passages: {e}")
            results = []
        
        return regularize_indices(results, len(documents))
        
class IndexGreedyConstrainedReranker(BaseReranker):
    """Reranker that uses constrained beam search to rank documents."""
    
    def __init__(self, llm: LLM, tokenizer: AutoTokenizer, random_seed: int=42, temperature: float = 0.0):
        raise NotImplementedError("This reranker type is currently not available. Please use FullRankGenerativeReranker instead.")
    
    def rerank(self, query: str, documents: List[str], random_seed: int=42, batch_size: int = 32) -> List[int]:
        prompt = format_prompt(query, documents, len(documents))
        valid_strings = [f"{i}]" for i, _ in enumerate(documents)]
        try:
            confidence_results = constrained_beam_search(
                valid_strings=valid_strings,
                llm=self.llm,
                tokenizer=self.tokenizer,
                user_messages=[prompt],
                assistant_prefix_template=" [",
                beam_num=200,
                max_tokens=32,
                mute_logging=True,
                batch_size=batch_size,
                greedy_sort=True,
            )

            results = [int(p[0].strip('[]')) for p in confidence_results[0] if p[0].strip('[]')]
        except Exception as e:
            print(f"Error reranking passages: {e}")
            results = []
        
        return regularize_indices(results, len(documents))
        
class ContentConstrainedReranker(BaseReranker):
    """Reranker that uses constrained beam search on titles to rank documents."""
    
    def __init__(self, llm: LLM, tokenizer: AutoTokenizer, random_seed: int=42, temperature: float = 0.0):
        raise NotImplementedError("This reranker type is currently not available. Please use FullRankGenerativeReranker instead.")
    
    def rerank(self, query: str, titles: List[str], random_seed: int=42, batch_size: int = 32) -> List[int]:
        prompt = format_prompt(query, titles, len(titles), prompt_template=PROMPT_TITLE_INDEX)
        valid_strings = [f'"{t}"' for t in titles]

        try:
            confidence_results = constrained_beam_search(
                valid_strings=valid_strings,
                llm=self.llm,
                tokenizer=self.tokenizer,
                user_messages=[prompt],
                assistant_prefix_template=' "',
                beam_num=200,
                max_tokens=32,
                mute_logging=True,
                greedy_sort=False,
                batch_size=batch_size,
            )
            results = [titles.index(p[0].strip('"')) for p in confidence_results[0] if p[0].strip('"')]
        except Exception as e:
            print(f"Error reranking titles: {e}")
            results = []
        
        return regularize_indices(results, len(titles))

class ContentGreedyTitleConstrainedReranker(BaseReranker):
    """Reranker that uses constrained beam search on titles to rank documents."""
    
    def __init__(self, llm: LLM, tokenizer: AutoTokenizer, random_seed: int=42, temperature: float = 0.0):
        raise NotImplementedError("This reranker type is currently not available. Please use FullRankGenerativeReranker instead.")
    
    def rerank(self, query: str, titles: List[str], random_seed: int=42, batch_size: int = 32) -> List[int]:
        prompt = format_prompt(query, titles, len(titles), prompt_template=PROMPT_TITLE_INDEX)
        valid_strings = [f'"{t}"' for t in titles]

        try:
            confidence_results = constrained_beam_search(
                valid_strings=valid_strings,
                llm=self.llm,
                tokenizer=self.tokenizer,
                user_messages=[prompt],
                assistant_prefix_template=' "',
                beam_num=200,
                max_tokens=32,
                mute_logging=True,
                greedy_sort=True,
                batch_size=batch_size,
            )
            results = [titles.index(p[0].strip('"')) for p in confidence_results[0] if p[0].strip('"')]
        except Exception as e:
            print(f"Error reranking titles: {e}")
            results = []

        return regularize_indices(results, len(titles))

class RerankerFactory:
    """Factory class to create reranker instances."""
    
    @staticmethod
    def create_reranker(
        reranker_type: str,
        llm: LLM,
        tokenizer: AutoTokenizer,
        temperature: float = 0.0
    ) -> BaseReranker:
        """Create a reranker instance based on the specified type.
        
        Args:
            reranker_type: Type of reranker ('generative', 'constrained', or 'title_constrained')
            llm: The LLM instance to use
            tokenizer: The tokenizer instance to use
            temperature: Temperature for sampling (default: 0.0)
            
        Returns:
            An instance of the specified reranker type
            
        Raises:
            ValueError: If reranker_type is not supported
        """
        if reranker_type.lower() == 'idx_generative':
            return FullRankGenerativeReranker(llm, tokenizer, 42, temperature)
        elif reranker_type.lower() == 'idx_constrained':
            return IndexConstrainedReranker(llm, tokenizer, 42, temperature)
        elif reranker_type.lower() == 'idx_greedy_constrained':
            return IndexGreedyConstrainedReranker(llm, tokenizer, 42, temperature)
        elif reranker_type.lower() == 'title_constrained':
            return ContentConstrainedReranker(llm, tokenizer, 42, temperature)
        elif reranker_type.lower() == 'title_greedy_constrained':
            return ContentGreedyTitleConstrainedReranker(llm, tokenizer, 42, temperature)
        else:
            raise ValueError(f"Unknown reranker type: {reranker_type}")


if __name__ == "__main__":
    # Example usage
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    
    # Initialize LLM and tokenizer
    llm = LLM(model=model_name, max_logprobs=152_064)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Create rerankers using factory
    generative_reranker = RerankerFactory.create_reranker('idx_generative', llm, tokenizer)
    constrained_reranker = RerankerFactory.create_reranker('idx_constrained', llm, tokenizer)
    greedy_constrained_reranker = RerankerFactory.create_reranker('idx_greedy_constrained', llm, tokenizer)
    title_constrained_reranker = RerankerFactory.create_reranker('title_constrained', llm, tokenizer)
    greedy_title_constrained_reranker = RerankerFactory.create_reranker('title_greedy_constrained', llm, tokenizer)
    
    # Test data
    import json
    pseudo_user_query = 'Are there any resources available for translating Tunisian Arabic dialect that contain both manually translated comments by native speakers and additional data augmented through methods like segmentation at stop words level?'
    other_doc_path = "data/litsearch/docs.json"
    with open(other_doc_path, 'r') as f:
        other_docs = json.load(f)
    pseudo_passages = [doc['doc_text'][:128] + "..." for doc in other_docs][:100]
    # Test rerankers
    generative_results = generative_reranker.rerank(pseudo_user_query, pseudo_passages)
    print("Doc + Index Generative Reranking Results:", generative_results)
    
    # constrained_results = constrained_reranker.rerank(pseudo_user_query, pseudo_passages)
    # print("Doc + Index Constrained Reranking Results:", constrained_results)
    
    # greedy_constrained_results = greedy_constrained_reranker.rerank(pseudo_user_query, pseudo_passages)
    # print("Doc + Index Greedy Constrained Reranking Results:", greedy_constrained_results)
    
    
    # title_generative_results = generative_reranker.rerank(pseudo_user_query, pseudo_titles)
    # print("Title + Index Generative Reranking Results:", title_generative_results)
    
    # title_constrained_results = constrained_reranker.rerank(pseudo_user_query, pseudo_titles)
    # print("Title + Index Constrained Reranking Results:", title_constrained_results)
    
    # title_greedy_constrained_results = greedy_constrained_reranker.rerank(pseudo_user_query, pseudo_titles)
    # print("Title + Index Greedy Constrained Reranking Results:", title_greedy_constrained_results)
    
    
    # title_itself_constrained_results = title_constrained_reranker.rerank(pseudo_user_query, pseudo_titles)
    # print("Title Itself Constrained Reranking Results:", title_itself_constrained_results)

    # title_itself_greedy_constrained_results = greedy_title_constrained_reranker.rerank(pseudo_user_query, pseudo_titles)
    # print("Title Itself Greedy Constrained Reranking Results:", title_itself_greedy_constrained_results)
    

