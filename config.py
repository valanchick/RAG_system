import os

# MODEL_ID = "Qwen/Qwen2.5-7B-Instruct" 
MODEL_ID = "facebook/opt-125m"
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

GEN_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_new_tokens": 512,
    "do_sample": True
}

DATA_PATH = "./data"
DB_PATH = "./vector_store_db"