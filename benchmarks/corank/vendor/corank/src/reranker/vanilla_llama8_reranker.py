from typing import Dict, List
from tqdm import tqdm
import random
import pickle
from src.reranker.llm_base import regularize_indices, format_prompt
from src.api.llm_online.chat import chat
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class Vanilla_llama8_Reranker():
    
    def __init__(self, context_doc_num: int, random_seed: int, temperature: float = 0.0, batch_size: int = 1024, max_retry: int = 1, prerank_model: str = "contriever"):
        self.context_doc_num = context_doc_num
        self.random_seed = random_seed
        self.temperature = temperature
        self.batch_size = batch_size
        self.max_retry = max_retry
        self.prerank_model = prerank_model

    def get_text2embed(self, dataset_name: str):
        with open(f"data/beir/{dataset_name}/text2embed_{self.prerank_model}.pkl", "rb") as f:
            text2embed = pickle.load(f)
        return text2embed
    
    def closest_psuedo_query(self, analysis, query_text: str, reranking_strategy: str, text2embed: Dict[str, List[float]]):

        query_embedding = text2embed[query_text]
        pseudo_queries = analysis["queries"]
        
        if not pseudo_queries:
            return ""
        
        # Find the pseudo query with highest cosine similarity to the original query
        valid_queries = [q for q in pseudo_queries if q in text2embed]
        
        if not valid_queries:
            return pseudo_queries[0] if pseudo_queries else ""
        
        # Convert embeddings to numpy arrays for sklearn
        query_embedding_np = np.array(query_embedding).reshape(1, -1)
        pseudo_embeddings = np.array([text2embed[q] for q in valid_queries])
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_embedding_np, pseudo_embeddings)[0]
        
        # Find the index of the most similar pseudo query
        most_similar_idx = np.argmax(similarities)
        most_similar_query = valid_queries[most_similar_idx]
        
        return most_similar_query
        
    def closest_keywords(self, analysis, query_text: str, reranking_strategy: str, text2embed: Dict[str, List[float]], top_k: int = 10):
        query_embedding = text2embed[query_text]
        keywords = analysis["keywords"]
        # if we have more than k keywords, find the top top_k keywords for highest cosine similarity
        if len(keywords) > top_k:
            # Reshape arrays for cosine_similarity
            query_embedding_np = np.array(query_embedding).reshape(1, -1)
            keywords = sorted(keywords, key=lambda x: cosine_similarity(query_embedding_np, np.array(text2embed[x]).reshape(1, -1))[0][0], reverse=True)[:top_k]
        # if we have less than k keywords, find the top k keywords for highest cosine similarity
        else:
            keywords = keywords
        
        # return the keywords as a string
        return ", ".join(keywords)
        
    def closest_complex_path(self, analysis, query_text: str, reranking_strategy: str, text2embed: Dict[str, List[float]], keywords_num=5):
        
        topic = analysis['topic']
        sections = analysis['sections']
        keywords = analysis['keywords']
        
        # find the section with the highest cosine similarity to the query
        section_embeddings = [text2embed[section] for section in sections]
        query_embedding = text2embed[query_text]
        
        # Reshape arrays for cosine_similarity
        query_embedding_np = np.array(query_embedding).reshape(1, -1)
        section_embeddings_np = np.array(section_embeddings)
        similarities = cosine_similarity(query_embedding_np, section_embeddings_np)[0]
        
        most_similar_section_idx = np.argmax(similarities)
        most_similar_section = sections[most_similar_section_idx]
        
        # find the top k keywords for the most similar query
        keywords_embeddings = [text2embed[keyword] for keyword in keywords]
        
        # Reshape arrays for cosine_similarity
        keywords_embeddings_np = np.array(keywords_embeddings)
        similarities = cosine_similarity(query_embedding_np, keywords_embeddings_np)[0]
        
        most_similar_keywords_idx = np.argsort(similarities)[-keywords_num:]
        most_similar_keywords = [keywords[i] for i in most_similar_keywords_idx]
        
        # return the most similar section and keywords
        complex_path = f"{topic}: {most_similar_section} -> {', '.join(most_similar_keywords)}"
        return complex_path
    
    def closest_form3(self, analysis, query_text: str, reranking_strategy: str, text2embed: Dict[str, List[float]], keywords_num=5):
        
        coarse_category = analysis['coarse_grained_category']
        fine_category = analysis['fine_grained_category']
        topic = analysis['topic']
        sections = analysis['sections']
        keywords = analysis['keywords']
        
        # find the section with the highest cosine similarity to the query
        section_embeddings = [text2embed[section] for section in sections]
        query_embedding = text2embed[query_text]
        
        # Reshape arrays for cosine_similarity
        query_embedding_np = np.array(query_embedding).reshape(1, -1)
        section_embeddings_np = np.array(section_embeddings)
        similarities = cosine_similarity(query_embedding_np, section_embeddings_np)[0]
        
        most_similar_section_idx = np.argmax(similarities)
        most_similar_section = sections[most_similar_section_idx]
        
        # find the top k keywords for the most similar query
        keywords_embeddings = [text2embed[keyword] for keyword in keywords]
        
        # Reshape arrays for cosine_similarity
        keywords_embeddings_np = np.array(keywords_embeddings)
        similarities = cosine_similarity(query_embedding_np, keywords_embeddings_np)[0]
        
        most_similar_keywords_idx = np.argsort(similarities)[-keywords_num:]
        most_similar_keywords = [keywords[i] for i in most_similar_keywords_idx]
                
        # return the most similar section and keywords
        complex_path = f"{coarse_category} -> {fine_category}: {topic} -> {most_similar_section} -> {', '.join(most_similar_keywords)}"
        return complex_path
    
    def closest_form2(self, analysis, query_text: str, reranking_strategy: str, text2embed: Dict[str, List[float]]):
        
        coarse_category = analysis['coarse_grained_category']
        fine_category = analysis['fine_grained_category']
        topic = analysis['topic']
        sections = analysis['sections']
        
        # find the section with the highest cosine similarity to the query
        section_embeddings = [text2embed[section] for section in sections]
        query_embedding = text2embed[query_text]
        
        # Reshape arrays for cosine_similarity
        query_embedding_np = np.array(query_embedding).reshape(1, -1)
        section_embeddings_np = np.array(section_embeddings)
        similarities = cosine_similarity(query_embedding_np, section_embeddings_np)[0]
        
        most_similar_section_idx = np.argmax(similarities)
        most_similar_section = sections[most_similar_section_idx]
        
        # return the most similar section
        complex_path = f"{coarse_category} -> {fine_category}: {topic} -> {most_similar_section}"
        return complex_path

    def closest_form1(self, analysis, query_text: str, reranking_strategy: str, text2embed: Dict[str, List[float]]):
        
        coarse_category = analysis['coarse_grained_category']
        fine_category = analysis['fine_grained_category']
        topic = analysis['topic']
        
        # return the most similar section
        complex_path = f"{coarse_category} -> {fine_category}: {topic}"
        return complex_path
    
    def get_doc_representation_per_strategy(self, analysis, query_text: str, reranking_strategy: str, text2embed: Dict[str, List[float]]):
        if "pseudo_query" in reranking_strategy or "form4" in reranking_strategy:
            representation = self.closest_psuedo_query(analysis, query_text, reranking_strategy, text2embed)
        elif "keywords" in reranking_strategy:
            representation = self.closest_keywords(analysis, query_text, reranking_strategy, text2embed)
        elif "complex_path" in reranking_strategy:
            representation = self.closest_complex_path(analysis, query_text, reranking_strategy, text2embed)
        elif "form3" in reranking_strategy:
            representation = self.closest_form3(analysis, query_text, reranking_strategy, text2embed)
        elif "form2" in reranking_strategy:
            representation = self.closest_form2(analysis, query_text, reranking_strategy, text2embed)
        elif "form1" in reranking_strategy:
            representation = self.closest_form1(analysis, query_text, reranking_strategy, text2embed)
        else:
            return analysis  # text of the document
        return representation
    
    def rerank(self, queryid2text: Dict[str, str], docid2text: Dict[str, str], pre_results: Dict[str, Dict[str, float]], shuffle: bool = False, reranking_strategy: str = None, dataset_name: str = None) -> Dict[str, Dict[str, float]]:
        
        random.seed(self.random_seed)
        
        if "pseudo_query" in reranking_strategy or "keywords" in reranking_strategy or "complex_path" in reranking_strategy or "form2" in reranking_strategy or "form3" in reranking_strategy or "form4" in reranking_strategy:
            text2embed = self.get_text2embed(dataset_name)
        else:
            text2embed = None
        
        # Prepare all prompts andmetadata in batches
        all_prompts = []
        query_metadata = []
        
        for query_id in tqdm(queryid2text, desc="Preparing prompts"):
            query_text = queryid2text[query_id]
            
            # get the id of the top k documents
            pre_results_for_query = pre_results[query_id]  # dict[str, float]
            
            top_doc_ids = sorted(pre_results_for_query, key=lambda x: pre_results_for_query[x], reverse=True)[:self.context_doc_num]
            # get the text of the top k documents
            
            top_doc_texts = [self.get_doc_representation_per_strategy(docid2text[doc_id], query_text, reranking_strategy, text2embed) for doc_id in top_doc_ids]

            # Create prompt and store with metadata
            prompt = format_prompt(query_text, top_doc_texts, self.context_doc_num)
            all_prompts.append(prompt)
            query_metadata.append((query_id, pre_results_for_query, top_doc_ids))
        
        # Process in batches
        total_queries = len(all_prompts)
        for batch_start in tqdm(range(0, total_queries, self.batch_size), desc="Processing batches"):
            batch_end = min(batch_start + self.batch_size, total_queries)
            batch_prompts = all_prompts[batch_start:batch_end]
            batch_metadata = query_metadata[batch_start:batch_end]
            
            # Try to process this batch with retry
            batch_responses = []
            retry_count = 0
            success = False
            
            while retry_count <= self.max_retry and not success:
                try:
                    batch_responses = chat(batch_prompts, temperature=self.temperature, seed=self.random_seed, model_name="meta/llama-3.1-8b-instruct")
                    success = True
                except Exception as e:
                    retry_count += 1
                    if retry_count <= self.max_retry:
                        print(f"Batch {batch_start//self.batch_size} failed, retrying ({retry_count}/{self.max_retry}): {e}")
                    else:
                        print(f"Batch {batch_start//self.batch_size} failed after {self.max_retry} retries: {e}")
                        batch_responses = [""] * len(batch_prompts)  # Empty responses for this batch
            
            # Process responses for this batch
            for idx, ((query_id, pre_results_for_query, top_doc_ids), response) in enumerate(zip(batch_metadata, batch_responses)):
                try:
                    response = response.strip()
                    if response:
                        reranked_doc_ids = [int(p.strip('[]')) for p in response.split(' > ') if p.strip('[]')]
                    else:
                        reranked_doc_ids = []
                except Exception as e:
                    print(f"Error parsing response for query {query_id}: {e}")
                    reranked_doc_ids = []
                
                reranked_doc_ids = regularize_indices(reranked_doc_ids, len(top_doc_ids))
                
                # update the pre_results with the reranked doc ids by re-assigning scores
                base_score = max(pre_results_for_query.values())
                for rank_idx, local_doc_id in enumerate(reranked_doc_ids):
                    global_doc_id = top_doc_ids[local_doc_id]
                    pre_results[query_id][global_doc_id] = base_score + 1/(rank_idx+1)
        
        return pre_results
