from typing import Dict, List, Tuple
import os
import json
import pytrec_eval

def evaluate(qrels: Dict[str, Dict[str, int]], 
             results: Dict[str, Dict[str, float]], 
             k_values: List[int]) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Evaluate retrieval results using standard IR metrics.
    
    Args:
        qrels: Dictionary of query relevance judgments
        results: Dictionary of retrieval results
        k_values: List of k values for evaluation metrics
        
    Returns:
        Tuple of dictionaries containing NDCG, MAP, Recall, and Precision metrics
    """
    # Initialize metric dictionaries
    metrics = {
        "ndcg": {},
        "map": {},
        "recall": {},
        "precision": {}
    }
    
    # Initialize metrics for each k value
    for k in k_values:
        metrics["ndcg"][f"NDCG@{k}"] = 0.0
        metrics["map"][f"MAP@{k}"] = 0.0
        metrics["recall"][f"Recall@{k}"] = 0.0
        metrics["precision"][f"P@{k}"] = 0.0
    
    # Prepare evaluation strings for pytrec_eval
    eval_strings = {
        "map": "map_cut." + ",".join(map(str, k_values)),
        "ndcg": "ndcg_cut." + ",".join(map(str, k_values)),
        "recall": "recall." + ",".join(map(str, k_values)),
        "precision": "P." + ",".join(map(str, k_values))
    }
    
    # Create evaluator and get scores
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, set(eval_strings.values()))
    scores = evaluator.evaluate(results)
    
    # Accumulate scores for each query
    for query_id, query_scores in scores.items():
        for k in k_values:
            metrics["ndcg"][f"NDCG@{k}"] += query_scores[f"ndcg_cut_{k}"]
            metrics["map"][f"MAP@{k}"] += query_scores[f"map_cut_{k}"]
            metrics["recall"][f"Recall@{k}"] += query_scores[f"recall_{k}"]
            metrics["precision"][f"P@{k}"] += query_scores[f"P_{k}"]
    
    # Average scores across all queries and round
    num_queries = len(scores)
    for metric_type in metrics:
        for k in k_values:
            key = f"{'NDCG' if metric_type == 'ndcg' else 'MAP' if metric_type == 'map' else 'Recall' if metric_type == 'recall' else 'P'}@{k}"
            metrics[metric_type][key] = round(metrics[metric_type][key] / num_queries, 5)
    
    # Print results
    for metric_name, metric_values in metrics.items():
        print(f"\n{metric_name.upper()} Metrics:")
        for k, value in metric_values.items():
            print(f"{k}: {value:.4f}")
    
    return metrics["ndcg"], metrics["map"], metrics["recall"], metrics["precision"]

def save_results(args, ndcg: Dict[int, float], _map: Dict[int, float], recall: Dict[int, float], precision: Dict[int, float], dataset_name: str, rerank_strategy: str, shuffle: int, score_results: Dict[str, Dict[str, float]]):
    """Save evaluation results to files.
    
    Args:
        args: Command line arguments
        ndcg: NDCG scores at different k values
        _map: MAP scores at different k values
        recall: Recall scores at different k values
        precision: Precision scores at different k values
        dataset_name: Name of the dataset
        rerank_strategy: Name of the reranking strategy
        shuffle: Number of shuffle iterations
        score_results: Reranking results
    """
    # Create output directory if it doesn't exist
    output_dir = f"res/{dataset_name}/val/rerank"
    os.makedirs(output_dir, exist_ok=True)
    
    root_dir = "res/rerank"
    dataset_specific_dir = os.path.join(root_dir, dataset_name)
    if not os.path.exists(dataset_specific_dir):
        os.makedirs(dataset_specific_dir)
    file_path = os.path.join(dataset_specific_dir, f"{rerank_strategy}_{args['random_seed']}_{args['temperature']}_{shuffle}_{args['prerank_model']}.json")
    results = {
        'dataset_name': dataset_name,
        'rerank_strategy': rerank_strategy,
        'ndcg': ndcg,
        '_map': _map,
        'recall': recall,
        'precision': precision
    }
    with open(file_path, 'w') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    if score_results is not None:
        file_path = os.path.join(root_dir,"scores", dataset_name, f"{rerank_strategy}_{args['random_seed']}_{args['temperature']}_{shuffle}_scores_{args['prerank_model']}.json")
        if not os.path.exists(os.path.dirname(file_path)):
            os.makedirs(os.path.dirname(file_path))
        with open(file_path, 'w') as f:
            json.dump(score_results, f, indent=4, ensure_ascii=False)
