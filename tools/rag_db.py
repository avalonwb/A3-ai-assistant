from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from tools.llm import get_embeding
from tools.load_docs import load_documents

# 本地PDF报告文档路径
ANIME_DOC_PATH = Path(__file__).parent.parent / "data" / "日本动画产业报告2025.pdf"

# Chroma本地目录
CHROMA_DIR = Path(__file__).resolve().parent.parent / "db" / "chroma_db"

# 可选，多专题时分集合用
COLLECTION_NAME = "t_anime"

_vectorstore = None

# 创建RAG数据库
def get_vectorstore():
  global _vectorstore

  if _vectorstore is None:
    # 初始化Chroma
    embeddings = get_embeding()
    _vectorstore = Chroma(
      persist_directory = str(CHROMA_DIR),
      embedding_function = embeddings,
      collection_name = COLLECTION_NAME,
    )

  return _vectorstore

# 加载并分割文档
def split_docs(doc_path, doc_type = 'txt'):
  # 加载文档
  documents = load_documents(doc_path, doc_type)

  # 分割文档
  text_spliter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n", "，", "。", " "]
  )

  chunks = text_spliter.split_documents(documents)
  return chunks

# 文档内容向量化并存入数据库
def add_vector():
  # 得到分割后的文档内容
  chunks = split_docs(ANIME_DOC_PATH, 'pdf')

  # 存入Chroma数据库
  vectorstore = get_vectorstore()
  vectorstore.add_documents(chunks)
