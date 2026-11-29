r"""
Qwen 聊天助手 —— FastAPI 服务入口

把「命令行里 input() 一问一答」改成「别人发 HTTP 请求过来」：
    用户 → POST /chat → 取该用户历史 → 拼模板 → 调模型 → 存历史 → 返回 JSON

启动（在本目录下）：
    ..\model\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
启动后：
    接口文档 http://127.0.0.1:8000/docs
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from llm import model, prompt
from memory import store
from schemas import ChatRequest, ChatResponse, HistoryResponse, Message

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("chat")

app = FastAPI(
    title="Qwen 聊天助手服务",
    description="把本地多轮聊天助手封装成可调用的 HTTP 服务（LangChain + 百炼兼容接口）",
    version="1.0.0",
)


@app.get("/health", summary="健康检查")
async def health():
    """探活：服务是否活着、用的哪个模型。"""
    return {"status": "ok", "model": model.model_name}


@app.post("/chat", response_model=ChatResponse, summary="对话（一次性返回）")
async def chat(req: ChatRequest):
    async with store.lock(req.user_id):          # ① 同一用户的请求排队
        history = store.get(req.user_id)          # ② 取该用户的历史消息
        prompt_value = prompt.invoke(
            {"chat_history": history, "user_input": req.message}
        )

        try:
            res = await model.ainvoke(prompt_value)   # ③ 异步调用：等模型时不阻塞其他请求
        except Exception as exc:
            log.exception("模型调用失败 user_id=%s", req.user_id)
            raise HTTPException(status_code=503, detail=f"模型调用失败：{exc}") from exc

        reply = res.content if isinstance(res.content, str) else str(res.content)
        store.add_turn(req.user_id, req.message, reply)   # ④ 把这一轮写回历史

        turns = store.turns(req.user_id)
        log.info("chat 完成 user_id=%s turns=%s 字数=%s", req.user_id, turns, len(reply))
        return ChatResponse(user_id=req.user_id, reply=reply, turns=turns)


@app.post("/chat/stream", summary="对话（流式返回，打字机效果）")
async def chat_stream(req: ChatRequest):

    async def generator():
        async with store.lock(req.user_id):
            history = store.get(req.user_id)
            prompt_value = prompt.invoke(
                {"chat_history": history, "user_input": req.message}
            )

            pieces: list[str] = []
            try:
                async for chunk in model.astream(prompt_value):
                    text = chunk.content
                    if isinstance(text, str) and text:
                        pieces.append(text)
                        yield text          # 收到一小段就立刻推给客户端
            except Exception as exc:
                # 此时响应头已经发出，不能再改用 HTTPException，只能在流里吐错误文本
                log.exception("流式调用失败 user_id=%s", req.user_id)
                yield f"\n[服务端错误] {exc}"
                return

            store.add_turn(req.user_id, req.message, "".join(pieces))

    return StreamingResponse(
        generator(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history/{user_id}", response_model=HistoryResponse, summary="查询某个用户的会话历史")
async def get_history(user_id: str):
    history = store.get(user_id)
    return HistoryResponse(
        user_id=user_id,
        turns=store.turns(user_id),
        messages=[
            Message(
                role="human" if m.type == "human" else "ai",
                content=m.content if isinstance(m.content, str) else str(m.content),
            )
            for m in history
        ],
    )


@app.delete("/history/{user_id}", summary="清空某个用户的会话历史")
async def clear_history(user_id: str):
    """换话题重新开始时调用，等价于原脚本里 messages_dict[user_id] = []。"""
    store.clear(user_id)
    return {"user_id": user_id, "turns": 0, "message": "该用户的会话历史已清空"}
