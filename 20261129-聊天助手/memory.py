"""
会话存储 —— 对应 test3.py 里的 messages_dict = {'user_id_1': [], 'user_id_2': []}

这里在原版基础上加了两个东西：
1. 每个 user_id 一把异步锁：同一个用户并发请求时不会把历史写乱；
2. 历史截断：只保留最近 MAX_TURNS 轮，防止聊久了上下文撑爆 token。

注意：数据存在内存里，服务重启即清空、多进程之间不共享。
"""

import asyncio

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

MAX_TURNS = 10  # 每个用户最多保留 10 轮（1 轮 = 1 问 + 1 答 = 2 条消息）


class SessionStore:
    def __init__(self, max_turns: int = MAX_TURNS) -> None:
        self.max_turns = max_turns
        self._history: dict[str, list[BaseMessage]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def lock(self, user_id: str) -> asyncio.Lock:
        """同一用户串行、不同用户并行。"""
        if user_id not in self._locks:
            self._locks[user_id] = asyncio.Lock()
        return self._locks[user_id]

    def get(self, user_id: str) -> list[BaseMessage]:
        return list(self._history.get(user_id, []))  # 返回副本，防止外部改动内部列表

    def add_turn(self, user_id: str, question: str, answer: str) -> None:
        history = self._history.setdefault(user_id, [])
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=answer))

        keep = self.max_turns * 2
        if len(history) > keep:
            del history[:-keep]  # 从头砍掉多余的旧消息

    def clear(self, user_id: str) -> None:
        self._history.pop(user_id, None)

    def turns(self, user_id: str) -> int:
        return len(self._history.get(user_id, [])) // 2


store = SessionStore()  # 全局唯一实例
