# 作业：把 Qwen 聊天助手封装成 FastAPI 服务



## 一、目录结构

```
├── main.py          # 服务入口，所有路由都在这（看懂这个文件就懂 80%）
├── llm.py           # 模型单例 + 提示词模板（≈ 课上 test3.py 上半部分）
├── memory.py        # 会话存储（≈ 课上 messages_dict，加了并发锁和截断）
├── schemas.py       # 请求/响应数据结构（Pydantic，负责校验 + 自动文档）
├── .env.example     # 配置模板（复制成 .env 再填值）
├── .gitignore       # 防止 .env 被误提交
└── README.md
```

## 二、环境准备

需要 Python 3.10+。

```bash
pip install -r requirements.txt
```

（可选）用虚拟环境：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## 三、配置模型

1. 把 `.env.example` 复制一份，改名为 `.env`：

```bash
copy .env.example .env      # Windows
cp .env.example .env        # Linux / Mac
```

2. 填入自己的 key，二选一：

**A. 官方百炼（推荐，个人账号即可申请：https://bailian.console.aliyun.com）**

```
QWEN_API_KEY=sk-你的key
QWEN_MODEL=qwen-plus
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

**B. 课堂网关**

```
QWEN_API_KEY=老师给的key
QWEN_MODEL=qwen4-max
QWEN_BASE_URL=https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1
```

> 用的哪个地址，模型名就要跟着换（`qwen-plus` / `qwen-max` 是官方名，`qwen4-max` 是课堂网关的名字）。
> 没有 key 时服务本身能启动、`/health` 和 `/history` 都正常，只有真正对话会返回 401。

## 四、启动

```bash
uvicorn main:app --reload --port 8000
```

看到这两行就是成功：

```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

打开 <http://127.0.0.1:8000/docs> —— 网页上直接能点接口、看参数说明，不用写前端。

## 五、接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 探活，返回服务状态和模型名 |
| POST | `/chat` | 对话，一次性返回完整回复 |
| POST | `/chat/stream` | 对话，流式返回（打字机效果） |
| GET | `/history/{user_id}` | 查某用户的历史 |
| DELETE | `/history/{user_id}` | 清空某用户的历史 |

请求体：

```json
{ "user_id": "u1", "message": "你好" }
```

响应：

```json
{ "user_id": "u1", "reply": "哎哟喂……", "turns": 1 }
```

命令行调用（bash / Linux）：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","message":"你好"}'
```

看流式效果（`-N` 关闭缓冲，字会一个个蹦出来）：

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","message":"讲个笑话"}'
```

PowerShell 里要把内层引号转义：

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{\"user_id\":\"u1\",\"message\":\"你好\"}'
```

## 六、设计要点

1. **模型只在模块顶层建一次**（`llm.py`）。写进路由函数 = 每个请求都重建对象，纯浪费。
2. **用 `ainvoke` / `astream` 而不是 `invoke`**。FastAPI 是异步框架，同步调用会把整个服务卡住，多人同时用就变排队。
3. **一个 user_id 一把 `asyncio.Lock`**。否则同一用户并发发两条，历史会写乱；不同用户互不影响。
4. **历史截断到 `MAX_TURNS = 10` 轮**（`memory.py` 里改常量）。不截断的话聊久了 token 会爆。
5. **key 放 `.env`**，`load_dotenv()` + `os.getenv`，代码里没有明文。
6. **异常统一转 503**，不把裸堆栈抛给客户端；流式接口因为响应头已发出，只能在流里吐错误文本。

## 七、已知边界

- 历史存内存：重启即清空、多进程（`--workers 2`）不共享。要持久化就把 `SessionStore` 换成 Redis，接口不用改。
- 流式接口生成期间持有该用户的锁：同一用户上一句没说完，下一句要等，这是为了保证历史顺序。

## 八、排错

| 现象 | 原因 / 处理 |
|---|---|
| `401 Invalid API-key` | key 失效或额度用尽，把有效 key 填进 `.env`，**重启服务**（改 `.env` 不会自动重载） |
| `503 模型调用失败` | 网关不可达 / 超时 / 限流，看终端日志里的完整报错 |
| `[Errno 10048]` 端口占用 | 换端口 `--port 8001`，或先关掉占用 8000 的进程 |
| `ModuleNotFoundError: fastapi` | 没装依赖，或激活的虚拟环境不对 |
| `ModuleNotFoundError: langchain_openai` | 同上，`pip install -r requirements.txt` |
