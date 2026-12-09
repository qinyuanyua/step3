"""主从结构（create_agent 版）。

主智能体只拆任务、派活、记账，不直接查天气也不做算术；
从智能体是另一个 create_agent，由 task 工具调用，只看到派给它的那一句 prompt。
"""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    ModelRequest,
    after_model,
    before_model,
    dynamic_prompt,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

# 读上一级目录里的 .env，拿 API_KEY
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

model = ChatOpenAI(
    model="deepseek-flash",
    api_key=os.getenv("API_KEY"),
    base_url="https://api.deepseek.com",
)


# 从智能体用的两个工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    # 只放行数字、四则运算和括号，防止 eval 执行别的代码
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


# 从智能体：一个独立的 create_agent，手里只有这两个工具，所以它没法再派任务
worker_agent = create_agent(
    model=model,
    tools=[get_weather, calculate],
    system_prompt="你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。",
)


# 一条任务：内容 + 状态
class Todo(BaseModel):
    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


# 把任务列表画成 [ ] / [>] / [x]，方便模型看进度
def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    marker = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
    lines = [f"{marker[t['status']]} {t['content']}" for t in todos]
    done = sum(t["status"] == "completed" for t in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


# 工具想同时"回模型一句话"和"改 state"，就得返回 Command
def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    return Command(
        update={"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update}
    )


# 提交整张任务列表，校验后写回 state
@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。每次都要提交整表，不要只改一条。"""
    if not todos:
        return _reply("Error: 任务列表不能为空", runtime.tool_call_id)
    if len(todos) > 20:
        return _reply("Error: 最多 20 条", runtime.tool_call_id)

    board = [todo.model_dump() for todo in todos]
    if sum(item["status"] == "in_progress" for item in board) > 1:
        return _reply("Error: 同时只能有一个 in_progress", runtime.tool_call_id)

    # 整表替换旧的任务列表
    return _reply(render_todos(board), runtime.tool_call_id, todos=board)


# 从智能体内部调用过什么工具，主对话看不到，只取它最后一条正式回复
def _final_text(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            return message.content if isinstance(message.content, str) else str(message.content)
    return "(no summary)"


# 派活：把当前 in_progress 的那一项交给从智能体
@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """把当前 in_progress 的任务派给从智能体。prompt 需要自包含。"""
    if not prompt.strip():
        return _reply("Error: prompt 不能为空", runtime.tool_call_id)

    todos = runtime.state.get("todos") or []
    running = [item for item in todos if item["status"] == "in_progress"]
    if len(running) != 1:
        return _reply("派活前要用 todo_write 把且只把一项设为 in_progress。", runtime.tool_call_id)

    print(f"[task] {running[0]['content']}")
    # 每次都新建一个消息列表，从智能体看不到主对话的历史
    result = worker_agent.invoke({"messages": [HumanMessage(content=prompt)]})
    return _reply(_final_text(result["messages"]), runtime.tool_call_id)


# 主智能体的 state：在 messages 之外，再加任务列表和"多久没更新"的计数
class DuoState(AgentState):
    todos: list[dict]
    rounds_since_todo: int


MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，
不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果够就改 completed 并把下一项改 in_progress。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。"""


# 每次调模型前，把固定规则和当前任务列表拼成 system prompt
@dynamic_prompt
def inject_todos(request: ModelRequest) -> str:
    todos = request.state.get("todos") or []
    return MASTER_PROMPT + "\n\n当前任务列表：\n" + render_todos(todos)


# 模型说完一次话就记一笔：调了 todo_write 清零，否则 +1
@after_model
def count_rounds(state: DuoState, runtime) -> dict:
    last = state["messages"][-1]
    names = [call["name"] for call in (getattr(last, "tool_calls", None) or [])]
    if "todo_write" in names:
        return {"rounds_since_todo": 0}
    return {"rounds_since_todo": state.get("rounds_since_todo", 0) + 1}


# 连续 3 轮没更新任务列表，就插一条提醒，并把计数清零
@before_model
def remind_todos(state: DuoState, runtime) -> dict | None:
    if state.get("rounds_since_todo", 0) < 3:
        return None
    return {
        "messages": [HumanMessage(content="<reminder>Update your todos.</reminder>")],
        "rounds_since_todo": 0,
    }


# 组装主智能体：工具只有"管任务列表"和"派活"两个
master_agent = create_agent(
    model=model,
    tools=[todo_write, task],
    middleware=[inject_todos, remind_todos, count_rounds],
    state_schema=DuoState,
)


# 打印每一轮到底发生了什么
def show(message) -> None:
    if getattr(message, "tool_calls", None):
        for call in message.tool_calls:
            print(f"  -> {call['name']}({call['args']})")
    elif getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
    else:
        print(f"  {message.content}")


if __name__ == "__main__":
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"

    for event in master_agent.stream(
        {"messages": [HumanMessage(content=question)], "todos": [], "rounds_since_todo": 0},
        stream_mode="updates",
    ):
        for node, update in event.items():
            if not isinstance(update, dict):
                continue
            messages = update.get("messages")
            # 只改了计数器之类的中间件步骤，跳过不打印
            if not messages and not update.get("todos"):
                continue
            print(f"\n[{node}]")
            if "todos" in update:
                print(render_todos(update["todos"]))
            if messages:
                show(messages[-1])
