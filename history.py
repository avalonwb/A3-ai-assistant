import sqlite3
from pathlib import Path
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langgraph.checkpoint.sqlite import SqliteSaver

# Sqlite本地目录,用于为 agent 保存短期记忆
SQL_DB_DIR = Path(__file__).resolve().parent / "db" / "chat_memory.db"

# 保存 RAG 链用到的 历史聊天记录
CHAT_HISTORY_DB_DIR = Path(__file__).resolve().parent / "db" / "rag_history.db"

_memory = None

# SQLite本地化短期记忆
def get_memory():
  global _memory
  
  # 初始化 SQLite 连接并创建 checkpointer
  if _memory is None:
    _memory = SqliteSaver(sqlite3.connect(SQL_DB_DIR, check_same_thread=False))

  return _memory

_rag_history_cache = {}

# 专门为 RAG 链提供标准聊天消息历史，与 Agent 的 SqliteSaver 物理隔离
def get_rag_history(session_id):

  # 如果该 session_id 的历史记录实例还没有被创建，就进行初始化并放入缓存
  if session_id not in _rag_history_cache:
    _rag_history_cache[session_id] = SQLChatMessageHistory(
      session_id = session_id,
      connection_string = f"sqlite:///{CHAT_HISTORY_DB_DIR}"
    )

  return _rag_history_cache[session_id]
