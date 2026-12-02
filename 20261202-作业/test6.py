


from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain.messages import ToolMessage
from langchain.tools import tool
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver


# 1. 模型（本地 Ollama） 
model = ChatOllama(model="qwen3.5:2b", base_url="http://127.0.0.1:11434")


# 2. 工具定义
class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


@tool(args_schema=GetWeatherInput)
def get_weather(city) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a, b) -> int:
    """相加"""
    return a + b


tools = [get_weather, add]


# 3. 工具调用
def run_tool(tool_name: str, parameters: dict) -> str:
    if tool_name == "get_weather":
        result = get_weather.invoke(parameters)
        return f"The weather in {parameters['city']} is {result}"
    if tool_name == "add":
        result = add.invoke(parameters)
        return f"The result of adding {parameters['a']} and {parameters['b']} is {result}"
    return "工具不存在"


# 4. 模型绑定工具 + 提示词
model_with_tools = model.bind_tools(tools)

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个个人助手。需要查天气或做加法时，调用对应工具；不需要工具时直接回答。"),
    MessagesPlaceholder(variable_name="history"),
])


# 5. State
# messages 自带 add_messages 追加合并，多轮记忆才保得住。
class State(MessagesState):
    pass


# 6. 节点函数 
def agent(state: State) -> State:
    """模型节点：拼提示词 -> 调模型 -> 把新消息追加进历史。"""
    prompt_value = chat_prompt.invoke({"history": state["messages"]})
    res = model_with_tools.invoke(prompt_value)
    return {"messages": state["messages"] + [res]}


def tools_node(state: State) -> State:
    """工具节点：取最后一条模型消息里的 tool_calls，逐个执行，结果写成 ToolMessage。"""
    last = state["messages"][-1]
    new_messages = []
    for call in last.tool_calls:
        tool_name = call["name"]
        parameters = call["args"]
        print("调用工具:", tool_name, parameters)
        result = run_tool(tool_name, parameters)
        new_messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
    return {"messages": state["messages"] + new_messages}


# 7. 条件边
def should_continue(state: State) -> str:
    """最后一条消息还要调工具 -> 回 tools；否则 -> END。"""
    last = state["messages"][-1]
    if last.tool_calls:
        return "tools"
    return END


# 8. 建图：START -> agent，agent 按条件分流，tools 回到 agent 
graph = StateGraph(State)

graph.add_node("agent", agent)
graph.add_node("tools", tools_node)

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, ["tools", END])
graph.add_edge("tools", "agent")


# 9. 检查点（InMemorySaver）
checkpoint = InMemorySaver()
compiled_graph = graph.compile(checkpointer=checkpoint)


#  10. 多轮对话主循环
if __name__ == "__main__":
    # 同一个 thread_id 共享历史（多轮）；换 thread_id 就是新会话（隔离）
    config = {"configurable": {"thread_id": "user1"}}

    while True:
        user_input = input("请输入你的问题: ")
        if user_input == "exit":
            break

        result = compiled_graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )

        print(result["messages"][-1].content)
        print("-" * 40)
