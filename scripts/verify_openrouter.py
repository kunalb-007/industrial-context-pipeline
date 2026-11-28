# scripts/verify_openrouter.py
import requests, os
from dotenv import load_dotenv
load_dotenv()

resp = requests.post(
    "https://openrouter.ai/api/v1/embeddings",
    headers={
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
        "Content-Type": "application/json"
    },
    json={"model": "nvidia/nemotron-3.5-embed-1b:free", "input": ["test"]}
)
resp.raise_for_status()
vec = resp.json()["data"][0]["embedding"]
print(f"OK — dim={len(vec)}")   # expect: OK — dim=2048