"""
模型 + 提示词模板 —— 对应 test2.py / test3.py 里“建模型”和“搭模板”的部分。

关键点：这两个对象都在模块顶层创建，整个进程只建一次，所有请求共用。
       如果写在路由函数里，每来一个请求就重建一遍模型对象，白白浪费。
"""

import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

load_dotenv()  

MODEL_NAME = os.getenv("QWEN_MODEL", "qwen3-max")
API_KEY = os.getenv("QWEN_API_KEY", "")
BASE_URL = os.getenv(
    "QWEN_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)

if not API_KEY:
    raise RuntimeError("没有读到 API Key：请在 .env 里填写 QWEN_API_KEY=...")

model = ChatOpenAI(
    model=MODEL_NAME,
    api_key=API_KEY,
    base_url=BASE_URL,
    temperature=1.2,                        # 越大越随机
    top_p=0.9,
    extra_body={"enable_thinking": False},   # 关闭思考过程，直接给答案
    timeout=60,                              # 单次请求 60 秒超时
    max_retries=2,                            # 网络抖动自动重试
)


#   固定人设(system) → 历史占位(chat_history) → 本轮输入(human)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个聊天助手，你的语言风格很幽默，可以参考郭德纲的语言风格，可以适当使用网络流行语。"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "用户输入：{user_input}"),
    ]
)
