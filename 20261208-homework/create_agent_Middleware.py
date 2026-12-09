"""
作业：只用 create_agent + 中间件，复现老师 主从结构.py 的主从架构与动态提示词。

和老师原版的区别（这就是作业要做的改造）：
  原来                          现在
  StateGraph 手工搭节点    ->   create_agent 一个函数搞定
  master() 里手工拼提示词  ->   @dynamic_prompt 中间件
  tools() 节点里注入提醒   ->   @after_model 计数 + @before_model 提醒
  ToolNode                 ->   create_agent 自带
"""

import os
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, ModelRequest, after_model, before_model, dynamic_prompt
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

# 复用老师目录下的 .env（里面有 API_KEY）
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

model = ChatOpenAI(
    model="deepseek-flash",
    api_key=os.getenv("API_KEY"),
    base_url="https://api.deepseek.com",
)


# ============================================================
# 一、从智能体能用的两个普通工具（原样照搬老师代码）
# ============================================================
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
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


# ============================================================
# 二、从智能体：就是一个 create_agent，被包在工具里调用
# ============================================================
SUB_PROMPT = "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。"

worker_agent = create_agent(
    model=model,
    tools=[get_weather, calculate],
    system_prompt=SUB_PROMPT,
)


# ============================================================
# 三、任务板：Todo 模型 + 渲染函数
# ============================================================
class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def render_todos(todos: list[dict]) -> str:
    """把任务列表画成 [ ] / [>] / [x] 的样子，给模型看。"""
    if not todos:
        return "No todos."
    marker = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
    lines = [f"{marker[t['status']]} {t['content']}" for t in todos]
    done = sum(t["status"] == "completed" for t in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    """工具想同时"回复模型"和"改 state"，就得返回 Command。
    这个是全篇唯一稍微绕的地方：messages 和 todos 一起交给图去更新。"""
    return Command(
        update={"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update}
    )


# ============================================================
# 四、主智能体的两个工具
# ============================================================
@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。每次都要提交整表，不要只改一条。"""
    if not todos:
        return _reply("Error: 任务列表不能为空", runtime.tool_call_id)
    if len(todos) > 20:
        return _reply("Error: 最多 20 条", runtime.tool_call_id)

    board = [t.model_dump() for t in todos]
    if sum(t["status"] == "in_progress" for t in board) > 1:
        return _reply("Error: 同时只能有一个 in_progress", runtime.tool_call_id)

    # 把校验后的整表写回 state，并回复模型一份好看的板子
    return _reply(render_todos(board), runtime.tool_call_id, todos=board)


def _final_text(messages: list) -> str:
    """从智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            return message.content if isinstance(message.content, str) else str(message.content)
    return "(no summary)"


@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """把当前 in_progress 的任务派给从智能体。prompt 必须自包含。"""
    if not prompt.strip():
        return _reply("Error: prompt 不能为空", runtime.tool_call_id)

    todos = runtime.state.get("todos") or []
    running = [t for t in todos if t["status"] == "in_progress"]
    if len(running) != 1:
        return _reply(
            "只有一个 in_progress 的任务才能派活，请先用 todo_write 调整列表。",
            runtime.tool_call_id,
        )

    print(f"  [子智能体开工] {running[0]['content']}")
    result = worker_agent.invoke({"messages": [HumanMessage(content=prompt)]})
    print("  [子智能体完成]")

    # 只把最后一句文字交回主对话，子 agent 的工具过程主 agent 看不到
    return _reply(_final_text(result["messages"]), runtime.tool_call_id)


# ============================================================
# 五、主智能体的 state：在 AgentState 上多加两个字段
# ============================================================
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


# ============================================================
# 六、三个中间件：这就是原来 master() 和 tools() 两个节点干的事
# ============================================================
@dynamic_prompt
def inject_todos(request: ModelRequest) -> str:
    """每次调模型前重新生成 system prompt：固定规则 + 当前任务列表。
    老师的做法是在 master() 里手工 f-string 拼，现在交给中间件。"""
    return MASTER_PROMPT + "\n\n当前任务列表：\n" + render_todos(request.state.get("todos") or [])


@after_model
def count_rounds(state: DuoState, runtime) -> dict:
    """模型每说一次话就记一笔：这次调了 todo_write 就清零，否则 +1。"""
    last = state["messages"][-1]
    names = [call["name"] for call in (getattr(last, "tool_calls", None) or [])]
    if "todo_write" in names:
        return {"rounds_since_todo": 0}
    return {"rounds_since_todo": state.get("rounds_since_todo", 0) + 1}


@before_model
def remind_todos(state: DuoState, runtime) -> dict | None:
    """连续 3 轮没更新任务列表，就插一条提醒，并把计数清零。"""
    if state.get("rounds_since_todo", 0) >= 3:
        return {
            "messages": [HumanMessage(content="<reminder>Update your todos.</reminder>")],
            "rounds_since_todo": 0,
        }
    return None


# ============================================================
# 七、主智能体：一个 create_agent 就是整张图
# ============================================================
master_agent = create_agent(
    model=model,
    tools=[todo_write, task],
    middleware=[inject_todos, remind_todos, count_rounds],
    state_schema=DuoState,
)


# ============================================================
# 八、跑一遍，把每一步打印出来
# ============================================================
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
            new_messages = update.get("messages")
            if not new_messages and not update.get("todos"):
                continue  # 只改了个计数器之类的中间件，跳过，免得刷屏
            print(f"\n[{node}]")
            if "todos" in update:
                print(render_todos(update["todos"]))
            if update.get("messages"):
                show(update["messages"][-1])
