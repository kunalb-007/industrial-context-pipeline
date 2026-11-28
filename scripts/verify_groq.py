# scripts/verify_groq.py
from config import GROQ_MODEL
from groq import Groq
import os
from dotenv import load_dotenv
load_dotenv()

client = Groq(api_key=os.environ["GROQ_API_KEY"])
resp = client.chat.completions.create(
    model=GROQ_MODEL,
    messages=[{"role": "user", "content": "Say OK"}]
)
print(resp.choices[0].message.content)   # expect: OK