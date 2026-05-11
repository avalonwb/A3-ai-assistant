import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings

load_dotenv()  # 从项目根目录加载 .env

_llm = None

_embeddings = None

def get_llm():
  global _llm
  # 初始化llm模型
  if not _llm:
    _llm = ChatOpenAI(
      model = os.getenv("QWEN3_MODEL"),
      api_key = os.getenv("QWEN3_API_KEY"),
      base_url = os.getenv("QWEN3_API_URL"),
      temperature = float(os.getenv("QWEN3_MODEL_TEMPERATURE", "0")),
      timeout = int(os.getenv("QWEN3_TIMEOUT", "30")),
      max_retries = int(os.getenv("QWEN3_MAX_RETRIES", "3")),
    )

  return _llm

def get_embeding():
  global _embeddings
  # 初始化embeding模型
  if not _embeddings:
    _embeddings = DashScopeEmbeddings(
      model = os.getenv("QWEN3_EMBEDING_MODEL"),
      dashscope_api_key = os.getenv("QWEN3_API_KEY"),
    )

  return _embeddings
