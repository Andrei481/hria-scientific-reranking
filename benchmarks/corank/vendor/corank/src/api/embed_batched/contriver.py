import torch
import numpy as np
import GPUtil
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict

class Contriever:
    
    def __init__(self, model_name: str = 'facebook/contriever'):
        """
        Initialize the Contriever model and tokenizer, and set the device.
        """
        # Select the most available GPU
        available_gpus = GPUtil.getAvailable(order="memory", limit=1, maxMemory=0.9)
        if available_gpus:
            self.device = torch.device(f"cuda:{available_gpus[0]}")
            print(f"Contriever Embedder using GPU: cuda:{available_gpus[0]}")
        else:
            self.device = torch.device("cpu")
            print("No GPU available, Contriever Embedder using CPU.")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # Set the model to evaluation mode

    def mean_pooling(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Perform mean pooling on the token embeddings while ignoring the padding tokens.
        """
        # Expand attention_mask for broadcasting and convert to bool
        mask = attention_mask.unsqueeze(-1).bool()
        # Zero out embeddings at positions corresponding to padding tokens
        token_embeddings = token_embeddings.masked_fill(~mask, 0.0)
        # Sum the embeddings for each token and divide by the number of valid tokens
        sum_embeddings = token_embeddings.sum(dim=1)
        lengths = attention_mask.sum(dim=1).unsqueeze(-1).clamp(min=1)
        sentence_embeddings = sum_embeddings / lengths
        return sentence_embeddings

    def __call__(self, texts: List[str], batch_size: int = 32) -> Dict[str, np.ndarray]:
        """
        Given a list of texts, return a dictionary mapping each text to its corresponding embedding 
        (as a numpy float32 array). The batch size for processing can be specified as a parameter.
        """
        results = {}
        with torch.no_grad():
            # Process texts in batches
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                # Tokenize the texts with padding and truncation
                inputs = self.tokenizer(batch_texts, padding=True, truncation=True, return_tensors='pt')
                # Move inputs to the specified device
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                # Get the model outputs (token embeddings)
                outputs = self.model(**inputs)
                token_embeddings = outputs[0]  # Use outputs[0] for token-level embeddings
                embeddings = self.mean_pooling(token_embeddings, inputs['attention_mask'])
                # Convert embeddings to numpy arrays with dtype float32
                embeddings = embeddings.cpu().numpy().astype(np.float32)
                # Map each text to its corresponding embedding
                for text, emb in zip(batch_texts, embeddings):
                    results[text] = emb
        return results

if __name__ == "__main__":
    contriever = Contriever()
    texts = ["Hello", "World", "Python"]
    print(contriever(texts))