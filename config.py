# config.py
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY            = os.environ["GROQ_API_KEY"]
OPENROUTER_API_KEY      = os.environ["OPENROUTER_API_KEY"]
NEO4J_URI               = os.environ["NEO4J_URI"]
NEO4J_USER              = os.environ["NEO4J_USER"]
NEO4J_PASSWORD          = os.environ["NEO4J_PASSWORD"]
USE_MCP_TRANSPORT       = os.getenv("USE_MCP_TRANSPORT", "false").lower() == "true"
CONFIDENCE_THRESHOLD    = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
GROQ_MODEL              = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENROUTER_EMBED_MODEL  = os.getenv("OPENROUTER_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b:free")