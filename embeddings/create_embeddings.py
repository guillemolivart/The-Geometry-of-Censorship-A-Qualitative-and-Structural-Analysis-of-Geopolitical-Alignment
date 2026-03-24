import os
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from dotenv import load_dotenv

def extract_giant_embeddings(repo_id, token):
    print(f"\n🚀 Starting extraction for: {repo_id}")
    
    try:
        # 1. Download the index (the file map)
        print("1. Fetching the file map (index.json)...")
        index_path = hf_hub_download(
            repo_id=repo_id, 
            filename="model.safetensors.index.json", 
            token=token
        )
        
        with open(index_path, 'r') as f:
            index = json.load(f)
        
        # 2. Locate which specific file contains the embedding matrix
        embed_key = "model.embed_tokens.weight"
        if embed_key not in index["weight_map"]:
            raise ValueError(f"Key '{embed_key}' not found in the index.")
            
        target_file = index["weight_map"][embed_key]
        print(f"2. Located! The matrix is inside the file: {target_file}")
        print("3. Downloading ONLY this file (this may take a few minutes, it's ~2GB - 4GB)...")
        
        # 3. Download only the piece of the puzzle we are interested in
        shard_path = hf_hub_download(
            repo_id=repo_id, 
            filename=target_file, 
            token=token
        )
        
        # 4. Open the file and extract the mathematical coordinates
        print("4. Opening the file and extracting the mathematical coordinates...")
        full_weights = load_file(shard_path)
        embedding_matrix = full_weights[embed_key]
        
        print(f"✅ TOTAL SUCCESS! Matrix shape: {embedding_matrix.shape}")
        return embedding_matrix
        
    except Exception as e:
        print(f"❌ Error during extraction: {e}")
        return None


load_dotenv()
MY_TOKEN = os.getenv("MY_TOKEN")

# 1. Western Model Extraction (Meta Llama 3.1 405B)
llama_repo = "meta-llama/Meta-Llama-3.1-405B"
embeddings_llama = extract_giant_embeddings(llama_repo, token = MY_TOKEN)

# Save the Western embedding matrix 
if embeddings_llama is not None:
    torch.save(embeddings_llama, "embeddings_western_llama3.pt")
    print("💾 Western Embedding Matrix saved as 'embeddings_western_llama3.pt'\n")

# 2. Chinese Model Extraction (DeepSeek V3 - 671B)
deepseek_repo = "deepseek-ai/DeepSeek-V3-Base"
embeddings_deepseek = extract_giant_embeddings(deepseek_repo, token = MY_TOKEN)

# Save the Chinese embedding matrix
if embeddings_deepseek is not None:
    torch.save(embeddings_deepseek, "embeddings_chinese_deepseek.pt")
    print("💾 Chinese Embedding Matrix saved as 'embeddings_chinese_deepseek.pt'\n")