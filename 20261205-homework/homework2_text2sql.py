# 作业二：LangGraph 开发 SQL 查询工具（Text-to-SQL，精简版）
# 流程：权限校验 -> Schema 检索 -> SQL 生成 -> 多层校验 -> EXPLAIN+执行 -> 结果校验 -> 自然语言回答
# 校验/结果失败回生成节点重写，最多 3 次。

import re
import sqlglot
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

from langchain_community.utilities import SQLDatabase
from langchain_community.tools import QuerySQLDatabaseTool

from langgraph.graph import StateGraph, START, END

# 数据库连接（本机 MySQL，按需修改）
DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_USER = "root"
DB_PASSWORD = "root"
DB_NAME = "day0817_2"        # 换库改成 day0817 即可

# 模型（百炼 qwen4-max）
model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XHDMYMR.2RBQ.MEUCIQCaP2RxKxNhYAcYtLKuxoJgZpfMm3Oaj5_jfqU4rtCzngIgObnRN4T9VlvWuH67OtxtHHx2GBxATM0vyx0eJeeY7Jw",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=0.3,          # SQL 生成用低温，输出更稳
    extra_body={"enable_thinking": False},
)

# 权限名单：只有 user5、user6、user7 可访问，其它一律拒绝
ALLOWED_USERS = {"user5", "user6", "user7"}

MAX_RETRY = 3

_runtime: dict = {"db": None, "tool": None}


# 状态
class SQLState(TypedDict):
    question: str
    user_id: str
    table_info: str
    query: str | None
    result: str | None
    error: str | None
    retry_count: int
    answer: str | None


# ① 权限校验
def check_permission(state: SQLState) -> SQLState:
    if state["user_id"] in ALLOWED_USERS:
        return {"error": None}
    return {"error": "无权限", "answer": "抱歉，你没有权限使用本 SQL 查询工具。"}


def route_permission(state: SQLState):
    return "select_schema" if state["user_id"] in ALLOWED_USERS else END


# ② Schema 检索：取全量表结构
def select_schema(state: SQLState) -> SQLState:
    tables = _runtime["db"].get_usable_table_names()
    return {"table_info": _runtime["db"].get_table_info(tables)}


# ③ SQL 生成
EXAMPLES = """
参考样例（employee 表：id, name, sex, salary, insert_date）：
- 问：工资最高的员工是谁？
  SQL：SELECT name, salary FROM employee ORDER BY salary DESC LIMIT 10;
- 问：男员工有哪些？
  SQL：SELECT name FROM employee WHERE sex = '男' LIMIT 10;
"""


def write_query(state: SQLState) -> SQLState:
    retry = state.get("retry_count", 0)
    prev_error = state.get("error", "")
    retry_info = f"上次出错：{prev_error}，请修正。" if retry > 0 and prev_error else ""

    prompt = PromptTemplate.from_template("""
你是 SQL 专家，只生成 MySQL 的 SELECT 语句，禁止 INSERT/UPDATE/DELETE/DROP 等写操作。
{retry_info}
{examples}
表结构：
{table_info}
问题：{question}
只返回一条可执行的 SELECT SQL，不要解释。
""")
    text = model.invoke(prompt.invoke({
        "retry_info": retry_info,
        "examples": EXAMPLES,
        "table_info": state["table_info"],
        "question": state["question"],
    })).content

    query = extract_sql(text)
    print(f"  [生成] 第 {retry + 1} 次：{query}")
    return {"query": query, "error": None, "result": None}


def extract_sql(text: str) -> str | None:
    """从模型返回里提取 SELECT 语句（兼容代码块、有无分号）"""
    if not text:
        return None
    m = re.search(r"SELECT\b.*?;", text, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(0).rstrip(";").strip()
    m = re.search(r"SELECT\b.*", text, re.IGNORECASE | re.DOTALL)
    return m.group(0).strip() if m else text.strip()


# ④ 多层校验：sqlglot 语法 + 关键字黑名单
def validate_sql(sql: str) -> tuple[bool, str]:
    if not sql:
        return False, "SQL 为空"
    blacklist = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
                 "TRUNCATE", "REPLACE", "EXEC", "GRANT", "REVOKE"]
    upper = sql.upper()
    try:
        parsed = sqlglot.parse_one(sql, dialect="mysql")
        if hasattr(parsed, "key") and parsed.key.upper() != "SELECT":
            return False, f"只允许 SELECT，不允许 {parsed.key.upper()}"
    except sqlglot.errors.ParseError as e:
        return False, f"语法错误：{e}"
    for kw in blacklist:
        if kw in upper:
            return False, f"含危险关键字 {kw}"
    return True, "通过"


def validate_query(state: SQLState) -> SQLState:
    query = state.get("query")
    retry = state.get("retry_count", 0)
    if not query:
        return {"query": None, "error": "未生成 SQL", "retry_count": retry + 1}

    ok, msg = validate_sql(query)
    if ok:
        print("  [校验] 通过")
        return {"query": query, "error": None, "retry_count": retry}
    print(f"  [校验] 失败：{msg}")
    return {"query": None, "error": f"{msg}；上次 SQL：{query}", "retry_count": retry + 1}


# ⑤ EXPLAIN 预检 + 执行
def execute_query(state: SQLState) -> SQLState:
    tool = _runtime["tool"]
    query = state["query"]
    try:
        tool.invoke(f"EXPLAIN {query}")          # 预检能否解析
        result = tool.invoke(query)              # 正式执行
        return {"result": str(result), "error": None}
    except Exception as e:
        return {"error": f"执行失败：{e}", "result": None}


# ⑥ 结果校验
def validate_result(state: SQLState) -> SQLState:
    result = state.get("result")
    if result is None or not result.strip() or "error" in result.lower():
        return {"error": "结果为空或异常", "retry_count": state.get("retry_count", 0) + 1}
    return {"error": None}


# 路由
def should_continue(state: SQLState):
    if state.get("retry_count", 0) >= MAX_RETRY:
        return "end"
    if state.get("query") and not state.get("error"):
        return "execute"
    return "rewrite"


def route_result(state: SQLState):
    return "write_query" if state.get("error") else "answer_nl"


# ⑦ 自然语言回答
def answer_nl(state: SQLState) -> SQLState:
    prompt = PromptTemplate.from_template("""
根据查询结果用简洁中文回答用户问题，不要堆砌表格数据。
问题：{question}
SQL：{query}
结果：{result}
回答：""")
    answer = model.invoke(prompt.invoke({
        "question": state["question"],
        "query": state["query"],
        "result": state["result"],
    })).content
    return {"answer": answer}


# 组装图
builder = StateGraph(SQLState)
builder.add_node("check_permission", check_permission)
builder.add_node("select_schema", select_schema)
builder.add_node("write_query", write_query)
builder.add_node("validate_query", validate_query)
builder.add_node("execute_query", execute_query)
builder.add_node("validate_result", validate_result)
builder.add_node("answer_nl", answer_nl)

builder.add_edge(START, "check_permission")
builder.add_conditional_edges("check_permission", route_permission, ["select_schema", END])
builder.add_edge("select_schema", "write_query")
builder.add_edge("write_query", "validate_query")
builder.add_conditional_edges(
    "validate_query", should_continue,
    {"execute": "execute_query", "rewrite": "write_query", "end": END},
)
builder.add_edge("execute_query", "validate_result")
builder.add_conditional_edges("validate_result", route_result, ["answer_nl", "write_query"])
builder.add_edge("answer_nl", END)

graph = builder.compile()


if __name__ == "__main__":
    _runtime["db"] = SQLDatabase.from_uri(
        f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    _runtime["tool"] = QuerySQLDatabaseTool(db=_runtime["db"])

    while True:
        user_id = input("\n用户 ID（user5/user6/user7 可查询，其它拒绝）：").strip()
        question = input("查询问题：").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break

        r = graph.invoke({
            "question": question, "user_id": user_id,
            "query": None, "result": None, "error": None,
            "retry_count": 0, "table_info": "", "answer": None,
        })
        print("\n结果：")
        print("回答：", r.get("answer"))
        print("SQL：", r.get("query"))
        print("数据：", r.get("result"))
        print("错误：", r.get("error"))
