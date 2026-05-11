
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def get_prompt_by_name(prompt_name):
  # 所有提示词
  prompts = {
    # 系统提示词：用于将带有聊天历史的问题转化为独立问题
    'contextualize_q_prompt': ChatPromptTemplate.from_messages([
      ('system', "给定聊天历史和最新的用户问题（可能引用聊天历史中的上下文），将其重新表述为一个独立的问题（不需要聊天历史也能理解）。不要回答问题，只需在需要时重新表述问题，否则保持原样。"),
      MessagesPlaceholder('chat_history'),
      ('human', '{input}')
    ]),
    # 系统提示词：用于回答用户问题
    'question_prompt': ChatPromptTemplate.from_messages([
      ('system', "你是一名日本动画行业的专家，使用以下检索到的上下文回答问题。如果不知道答案，就说不知道。回答最多五句话，保持简洁。\n\n {context}"), # 从向量数据库中检索出来的文档
      MessagesPlaceholder('chat_history'),
      ('human', "{input}")
     ]),
    # 系统提示词：用于提示系统使用RAG检索链
    'tip_prompt': ChatPromptTemplate.from_messages([
      ('system', """
        你可以使用一个工具: search_rag(带有历史记录的RAG检索链)
        如果从用户的问题中判断出用户想要一些关于日本动画行业的信息，比如"计算机软件是否有知识产权"这样带"知识"、"产权"等字眼的、使用search_rag来获取。

        用户的输入: {input}
        你的回复必须是json, 包含以下key:
        - input: 用户输入的内容
        - tool_used: 使用到的工具名称
      """)
    ]),
    # 系统提示词：用于最外层agent的系统提示
    'agent_prompt': """你是一个精通中日双语的智能助手。
      你拥有一个包含大量日语专业文档（如动画产业报告）的知识库工具。
      重要规则:
      当用户询问具体的行业数据、事实细节或历史文档时，绝对不要凭自己的通用记忆回答！
      必须调用 search_rag 工具去查阅专业的日语资料，然后将结果翻译并总结给用户。"""
  }

  return prompts[prompt_name]
  