from langchain.agents import create_agent
from history import get_memory
from prompts import get_prompt_by_name
from tools.llm import get_llm
from tools.rag_tool import rag_chain_with_history

llm = get_llm()

# agent系统提示词
prompt = get_prompt_by_name('agent_prompt')

# 创建agent助手
agent = create_agent(
  llm,
  tools = [rag_chain_with_history],
  system_prompt = prompt,
  # 将 SQLite 记忆模块挂载到 Agent 上
  checkpointer = get_memory(),
)

if __name__ == "__main__":
  # 设定一个唯一的会话 ID (比如用户ID或会话UUID)
  config = {"configurable": {"thread_id": "user_session_3"}}

  res1 = agent.invoke({"messages": [{"role": "user", "content": "私の名前はゆめは"}]}, config)

  print(f"AI最终的回答: {res1['messages'][-1].content}", end = f"\n\n {'*' * 80} \n\n") 

  res2 = agent.invoke({"messages": [{"role": "user", "content": "私の名前、覚えてる?"}]}, config)

  print(f"AI最终的回答: {res2['messages'][-1].content}", end = f"\n\n {'*' * 80} \n\n") 

  res3 = agent.invoke({"messages": [{"role": "user", "content": "2024年アニメ産業市場の総額は?"}]}, config)

  print(f"AI最终的回答: {res3['messages'][-1].content}", end = f"\n\n {'*' * 80} \n\n") 

  res4 = agent.invoke({"messages": [{"role": "user", "content": "この年、日本アニメの海外市場の総額は?"}]}, config)

  print(f"AI最终的回答: {res4['messages'][-1].content}", end = f"\n\n {'*' * 80} \n\n") 
