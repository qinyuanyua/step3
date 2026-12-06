# 作业一：主从架构 + 子 Agent 重写功能


from typing import TypedDict, Annotated

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver

# 模型
model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XHDMYMR.2RBQ.MEUCIQCaP2RxKxNhYAcYtLKuxoJgZpfMm3Oaj5_jfqU4rtCzngIgObnRN4T9VlvWuH67OtxtHHx2GBxATM0vyx0eJeeY7Jw",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=0.7,
    extra_body={"enable_thinking": False},
)


# 子 Agent 的工具
class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """两个数相加"""
    return a + b


class WeatherInput(BaseModel):
    city: str = Field(description="城市名称")


@tool(args_schema=WeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"{city}的天气是晴天，气温 22 度。"


# 子 Agent 工厂：结构同 test9，模型 <-> ToolNode 闭环
def build_sub_agent(system_prompt: str, tools: list):
    sub_model = model.bind_tools(tools)
    sub_tool_node = ToolNode(tools=tools)

    def sub_chatbot(state: MessagesState):
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ])
        result = (prompt | sub_model).invoke({"messages": state["messages"]})
        for tc in result.tool_calls:  # 子 Agent 的工具决策日志
            print(f"  [子] {tc['name']}({tc['args']})")
        return {"messages": [result]}

    def continue_to_tool(state: MessagesState):
        return "sub_tools" if state["messages"][-1].tool_calls else END

    builder = StateGraph(MessagesState)
    builder.add_node("sub_chatbot", sub_chatbot)
    builder.add_node("sub_tools", sub_tool_node)
    builder.add_edge(START, "sub_chatbot")
    builder.add_conditional_edges("sub_chatbot", continue_to_tool, ["sub_tools", END])
    builder.add_edge("sub_tools", "sub_chatbot")
    return builder.compile()


# 两个专职子 Agent：数学子 Agent（add）、天气子 Agent（get_weather）
math_graph = build_sub_agent(
    "你是数学小老师，只算数，必须调 add 工具，用一句话给结论。",
    [add],
)
weather_graph = build_sub_agent(
    "你是天气播报员，必须调 get_weather 工具；没说城市就用成都。",
    [get_weather],
)


def last_answer(result) -> str:
    """只回传子 Agent 的最后一条结论，避免把子图中间消息全带进主图上下文"""
    return result["messages"][-1].content or "子 Agent 没有给出结论"


# 主 Agent 派发给子 Agent 的工具
class TaskInput(BaseModel):
    task: str = Field(description="交给子 Agent 的一句话任务；重写时请带上上次结果和反馈")


@tool(args_schema=TaskInput)
def call_math_agent(task: str) -> str:
    """数学、算术、计算题交给数学子 Agent。"""
    print(f"  [主->子·数学] {task}")
    return last_answer(math_graph.invoke({"messages": [("user", task)]}))


@tool(args_schema=TaskInput)
def call_weather_agent(task: str) -> str:
    """天气、气温问题交给天气子 Agent。"""
    print(f"  [主->子·天气] {task}")
    return last_answer(weather_graph.invoke({"messages": [("user", task)]}))


# 主图状态定义
class State(TypedDict):
    messages: Annotated[list, add_messages]  # 对话历史，追加
    sub_result: str                          # 子 Agent 最新结果（覆盖式更新）
    rewrite_count: int                       # 已重写次数
    feedback: str                            # 主 Agent 对上次结果的不满意原因
    acceptable: bool                         # 复核结论：子结果是否合适


MAIN_PROMPT = """你是“学习管家”，只安排活儿、不亲自干活。
1. 数学计算 -> 必须调 call_math_agent，不要自己算。
2. 天气 -> 必须调 call_weather_agent，不要自己编。
3. 其它闲聊 -> 直接回答，不要乱调工具。
4. 派活时把任务压缩成一句话。
5. 如果上下文中带有“上次子结果”和“反馈”，说明这是重写：把反馈要求一并交代给同一个子 Agent，让它修正后再返回。"""

main_model = model.bind_tools([call_math_agent, call_weather_agent])
main_tool_node = ToolNode(tools=[call_math_agent, call_weather_agent])


# 主 Agent 节点：理解任务、决定派给谁
def main_chatbot(state: State) -> State:
    prompt = ChatPromptTemplate.from_messages([
        ("system", MAIN_PROMPT),
        MessagesPlaceholder(variable_name="messages"),
    ])
    result = (prompt | main_model).invoke({"messages": state["messages"]})
    for tc in result.tool_calls:  # 主 Agent 的派活日志
        print(f"  [主] {tc['name']}({tc['args']})")
    return {"messages": [result]}


# 主图条件边：有没有工具调用
def route_main(state: State):
    return "main_tools" if state["messages"][-1].tool_calls else END


# 同步子结果：把工具节点返回的子结果写回 state.sub_result
def sync_sub_result(state: State) -> State:
    last_message = state["messages"][-1]
    sub_result = getattr(last_message, "content", "") or ""
    return {"sub_result": sub_result}


# 复核结果（方案 a：主模型亲自读子结果判断行不行）
class ReviewResult(BaseModel):
    acceptable: bool = Field(description="子结果是否合适、能否回答用户原始问题")
    feedback: str = Field(description="不合适时给出具体修改原因；合适时填空字符串")
    final_answer: str = Field(description="给用户的最终答复；不合适时可暂留空")


def review(state: State) -> State:
    sub_result = state.get("sub_result", "")
    history = state["messages"]
    # 把最近一轮用户诉求和子结果一起交给主模型复核
    review_prompt = ChatPromptTemplate.from_messages([
        ("system", "你在复核子 Agent 返回的结果。判断它是否准确、完整地回答了用户原始问题。"),
        MessagesPlaceholder(variable_name="messages"),
        ("user", "子 Agent 的结果：{sub_result}\n请判断是否合格。"),
    ])
    review_llm = model.with_structured_output(ReviewResult)
    review_result = review_llm.invoke(
        review_prompt.invoke({"messages": history, "sub_result": sub_result})
    )

    rewrite_count = state.get("rewrite_count", 0)

    if review_result.acceptable:
        # 合格：主 Agent 覆写成最终答复
        return {
            "acceptable": True,
            "feedback": "",
            "sub_result": sub_result,
            "rewrite_count": rewrite_count,
            "messages": [AIMessage(content=review_result.final_answer or sub_result)],
        }

    # 不合格：记录反馈和上次结果，计数 +1；同时把反馈写进消息历史，
    # 让下一轮主 Agent 能看到“上次结果 + 为什么不合格”，再交同一子 Agent 修正
    print(f"  [复核] 不合格，原因：{review_result.feedback}")
    return {
        "acceptable": False,
        "feedback": review_result.feedback,
        "sub_result": sub_result,
        "rewrite_count": rewrite_count + 1,
        "messages": [HumanMessage(
            content=f"上次子 Agent 结果：{sub_result}\n复核反馈：{review_result.feedback}\n请让同一个子 Agent 按反馈修正后再返回。"
        )],
    }


# 复核后的路由：合格/超限结束；不合格回主 Agent 重写
MAX_REWRITE = 2


def route_review(state: State):
    if state.get("acceptable", True):
        return END
    if state.get("rewrite_count", 0) >= MAX_REWRITE:
        print("  [复核] 已达重写上限，返回当前结果。")
        return END
    # 回到主 Agent，带上 feedback 让同一个子 Agent 修正
    return "main_chatbot"


# 组装主图
builder = StateGraph(State)
builder.add_node("main_chatbot", main_chatbot)
builder.add_node("main_tools", main_tool_node)
builder.add_node("sync_sub_result", sync_sub_result)
builder.add_node("review", review)

builder.add_edge(START, "main_chatbot")
builder.add_conditional_edges("main_chatbot", route_main, ["main_tools", END])
builder.add_edge("main_tools", "sync_sub_result")
builder.add_edge("sync_sub_result", "review")
builder.add_conditional_edges("review", route_review, [END, "main_chatbot"])

graph = builder.compile(checkpointer=InMemorySaver())  # 主图保留会话记忆


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "master-slave-1"}}
    while True:
        text = input("\n[你] ")
        if text.strip().lower() in {"exit", "quit", "q"}:
            print("再见！")
            break

        # 每轮先把上一轮的反馈/结果清空，避免串到下一个新问题
        r = graph.invoke(
            {
                "messages": [("user", text)],
                "sub_result": "",
                "rewrite_count": 0,
                "feedback": "",
                "acceptable": True,
            },
            config=config,
        )
        print(f"[主 Agent] {r['messages'][-1].content}")
