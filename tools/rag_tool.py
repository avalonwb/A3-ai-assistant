from langchain_core.runnables import RunnableConfig, RunnableWithMessageHistory

from history import get_rag_history
from prompts import get_prompt_by_name
from tools.llm import get_llm
from tools.rag_db import get_vectorstore
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain.tools import tool

llm = get_llm()

system_prompt = get_prompt_by_name('contextualize_q_prompt')

vectorstore = get_vectorstore()

retriever = vectorstore.as_retriever(search_kwargs = {'k': 2})

# 带有上下文感知的链
history_aware_retriever = create_history_aware_retriever(
  llm,
  retriever,
  system_prompt
)

question_prompt = get_prompt_by_name('question_prompt')

# 创建文档处理链
question_chain = create_stuff_documents_chain(llm, question_prompt)

# 创建RAG检索链
rag_chain = create_retrieval_chain(history_aware_retriever, question_chain)

# 包装历史记录的处理链
chain_with_history = RunnableWithMessageHistory(
  rag_chain,
  get_session_history = get_rag_history,
  input_messages_key = 'input',
  history_messages_key = 'chat_history',
  output_messages_key = 'answer'
)

@tool("search_rag", description = "专门用于检索和回答关于日本动画产业、市场数据及行业报告的专业问题。本工具的核心知识库为日语资料。当用户使用中文或日文询问具体的统计数据，必须优先调用此工具进行精准检索。")
def rag_chain_with_history(
  query: str, 
  config: RunnableConfig # 自动注入当前的 config
):
  print(f"RAG 工具被触发，正在检索: {query}")
  print(f"RAG 工具被触发, 当前会话的thread_id: {config.get('configurable').get('thread_id')}")
  
  # 从 config 中提取 thread_id，并将其作为 session_id 传给 RAG 链
  thread_id = config.get("configurable", {}).get("thread_id", "default_thread")
  
  response = chain_with_history.invoke(
    {"input": query},
    config = {"configurable": {"session_id": thread_id}} # RAG检索时也用 agent 短期记忆的 thread_id
  )

  print(f"RAG 工具被触发, RAG 查询后返回的结果: {response.get('answer', '')}")
  print(f"RAG 工具被触发, RAG 查询引用的文档: {response.get('context', '')}")
  print(f"RAG 工具被触发, RAG 引用的历史记录为: {response.get('chat_history', '')}")

  return response
