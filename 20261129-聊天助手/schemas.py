"""
数据形状（Pydantic 模型）

作用有两个：
1. 校验：请求体字段缺失 / 类型不对 / message 为空，FastAPI 在进入业务代码之前就返回 422；
2. 文档：Field 里的 description 会直接显示在 /docs 页面上。
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    user_id: str = Field(
        default="default",
        max_length=64,
        description="用户唯一标识。同一个 user_id 的多次请求共享同一份对话历史。",
    )
    message: str = Field(
        ...,
        min_length=1,
        description="用户这一轮的输入内容。",
    )


class ChatResponse(BaseModel):
    user_id: str = Field(description="用户标识，原样返回。")
    reply: str = Field(description="模型这一轮的回复。")
    turns: int = Field(description="该用户当前累计的对话轮数（1 轮 = 1 问 + 1 答）。")


class Message(BaseModel):
    role: str = Field(description="human = 用户，ai = 模型。")
    content: str = Field(description="该条消息的文本内容。")


class HistoryResponse(BaseModel):
    user_id: str
    turns: int
    messages: list[Message] = Field(description="该用户当前保留的历史消息（已按 MAX_TURNS 截断）。")
