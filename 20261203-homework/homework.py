# 主 agent + 子 agent 主从模式；子图 = ToolNode 最小 agent（结构同 test9）
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver

model = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")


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


def build_sub_agent(system_prompt: str, tools: list):  # 子 agent 工厂：把 test9 的图抄一遍
    sub_model = model.bind_tools(tools)
    sub_tool_node = ToolNode(tools=tools)

    def sub_chatbot(state: MessagesState):
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ])
        result = (prompt | sub_model).invoke({"messages": state["messages"]})
        for tc in result.tool_calls:  # 子 agent 的工具决策日志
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


math_graph = build_sub_agent("你是数学小老师，只算数，必须调 add，用一句话给结论。", [add])
weather_graph = build_sub_agent("你是天气播报员，必须调 get_weather；没说城市就用成都。", [get_weather])


def last_answer(result) -> str:  # 只回传子 agent 的结论（优化上下文）
    return result["messages"][-1].content or "子 agent 没有给出结论"


class TaskInput(BaseModel):
    task: str = Field(description="交给子 agent 的一句话任务，不超过30字")


@tool(args_schema=TaskInput)
def call_math_agent(task: str) -> str:
    """数学、算术、计算题交给数学子 agent。"""
    print(f"  [主->子] {task}")
    return last_answer(math_graph.invoke({"messages": [("user", task)]}))


@tool(args_schema=TaskInput)
def call_weather_agent(task: str) -> str:
    """天气、气温问题交给天气子 agent。"""
    print(f"  [主->子] {task}")
    return last_answer(weather_graph.invoke({"messages": [("user", task)]}))


MAIN_PROMPT = """你是"学习管家"，只安排活儿、不亲自干活。
1. 数学计算 -> 必须调 call_math_agent，不要自己算。
2. 天气 -> 必须调 call_weather_agent，不要自己编。
3. 其它闲聊 -> 直接回答，不要乱调工具。
4. 派活时把任务压缩成一句话。"""

main_model = model.bind_tools([call_math_agent, call_weather_agent])
main_tool_node = ToolNode(tools=[call_math_agent, call_weather_agent])


def main_chatbot(state: MessagesState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", MAIN_PROMPT),
        MessagesPlaceholder(variable_name="messages"),
    ])
    result = (prompt | main_model).invoke({"messages": state["messages"]})
    for tc in result.tool_calls:  # 主 agent 的派活日志
        print(f"  [主] {tc['name']}({tc['args']})")
    return {"messages": [result]}


def main_route(state: MessagesState):
    return "main_tools" if state["messages"][-1].tool_calls else END


builder = StateGraph(MessagesState)
builder.add_node("main_chatbot", main_chatbot)
builder.add_node("main_tools", main_tool_node)
builder.add_edge(START, "main_chatbot")
builder.add_conditional_edges("main_chatbot", main_route, ["main_tools", END])
builder.add_edge("main_tools", "main_chatbot")
graph = builder.compile(checkpointer=InMemorySaver())  # 主图有记忆，子图没有


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "main-1"}}
    while True:
        text = input("\n[你] ")
        if text.strip().lower() in {"exit", "quit", "q"}:
            break
        r = graph.invoke({"messages": [("user", text)]}, config=config)
        print(f"[主 agent] {r['messages'][-1].content}")
