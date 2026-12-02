# LangGraph 完善与优化保险顾问 Agent 笔记

> 日期：2026-12-02
> 主题：用 LangGraph 把保险智能顾问从"单一 Agent"升级为"主图 + 子图"的多工作流编排架构
> 涉及代码：`app/agents/`（orchestrator / intent_router / chitchat / insurance_advisor / tools / schemas / context）与 `app/modules/chat/service.py`

---

## 目录

1. [Thinking In LangGraph](#1-thinking-in-langgraph)
2. [主 Graph](#2-主-graph)
3. [意图识别](#3-意图识别)
4. [闲聊](#4-闲聊)
5. [完善保险推荐 Agent](#5-完善保险推荐-agent)
6. [踩坑记录](#6-踩坑记录)

---

## 1. Thinking In LangGraph

### 1.1 编程范式：一切皆"图"

LangGraph 的核心思想是把 Agent 拆成 **状态（State）→ 节点（Node）→ 边（Edge）**，用一张有向图描述业务流转。构建一个图的生命周期是固定的"五步"：

```python
graph_builder = StateGraph(MyState)    # ① 定义状态
graph_builder.add_node("name", func)   # ② 注册节点
graph_builder.add_edge(START, "name")  # ③ 连接边
graph = graph_builder.compile()        # ④ 编译
graph.invoke(input)                    # ⑤ 执行
```

### 1.2 本项目用到的关键机制

| 机制 | 作用 | 在本项目中的体现 |
|------|------|------------------|
| **State** | 节点间共享的数据结构 | `InsuranceAgentState`（继承 `MessagesState`，扩展工作流与引用字段） |
| **Node** | 一个处理步骤 | `route_node`、各工作流节点 |
| **Edge** | 节点连接与执行顺序 | `START → route → 各工作流 → END` |
| **Command** | 节点内"更新状态 + 动态跳转" | 意图路由返回 `Command(update=..., goto=...)` |
| **Checkpointer** | 持久化状态，支持多轮与中断恢复 | `AsyncPostgresSaver`（PostgreSQL） |
| **Subgraph** | 把完整 Agent 当节点嵌入 | 闲聊、保险推荐都是子图 |
| **Interrupt** | 人工介入（HITL） | `save_insurance_plan` 确认保存方案 |
| **Runtime Context** | 注入只读运行时信息 | `InsuranceAgentContext`（user_id） |

### 1.3 为什么要用图编排

- **模块化**：闲聊、推荐、理赔、转人工各自独立成子图，互不干扰。
- **可控**：意图识别后显式路由到指定工作流，不再是一个黑盒 Agent 大杂烩。
- **有记忆**：checkpointer 按 `thread_id` 保存多轮状态。
- **可中断**：需要用户确认的环节用 `interrupt()` 暂停，等用户决策后恢复。

---

## 2. 主 Graph

### 2.1 整体架构

```mermaid
graph TD
    START --> route["route<br/>意图识别"]
    route -->|"recommendation_plan"| rec["recommendation_plan<br/>保险推荐 Agent 子图"]
    route -->|"chit_chat"| chat["chit_chat<br/>闲聊子图"]
    route -->|"claim"| claim["claim<br/>理赔"]
    route -->|"human_handoff"| handoff["human_handoff<br/>转人工"]
    route -->|"fallback"| fallback["fallback<br/>兜底"]
    rec --> END
    chat --> END
    claim --> END
    handoff --> END
    fallback --> END
```

主图只有一个入口 `route`，负责"先识别意图，再分发到对应工作流"，所有工作流执行完都回到 `END`。

### 2.2 状态定义（`schemas.py`）

```python
from langgraph.graph import MessagesState
from typing import Literal, Optional, Annotated

# 路由意图常量
Intent = Literal["chit_chat", "recommendation_plan", "claim", "human_handoff", "fallback"]

# 引用溯源信息的自定义 reducer：把新增引用合并进旧字典
def merge_additional_info(old, new):
    if not old:
        return new
    old.update(new)
    return old

class InsuranceAgentState(MessagesState):
    previous_workflow: Optional[Intent]                          # 上一轮工作流
    active_workflow: Optional[Intent]                            # 本轮工作流
    additional_info: Annotated[dict[str, Any], merge_additional_info]  # 引用溯源
```

要点：

- `MessagesState` 已内置 `messages` 字段（用 `add_messages` reducer 自动追加消息）。
- `previous_workflow` / `active_workflow` 是自定义字段，用于给意图识别提供上下文、给闲聊做次数重置。
- `additional_info` 用**自定义 reducer**，多轮引用会合并而不是互相覆盖。

### 2.3 意图路由节点（`route_node`）

```python
async def route_node(state: InsuranceAgentState) -> Command[Intent]:
    # 1. 本轮把上次记录的 active_workflow 变成 previous_workflow
    previous_workflow = state.get('active_workflow', '')

    # 2. 取上一轮 AI 消息 + 上一轮工作流作为上下文
    final_ai_message = find_final_ai_message(state['messages'])
    context = f'上一轮对话的工作流:{previous_workflow}\n上一轮对话的AI消息:{final_ai_message}'
    message = state['messages'][-1]

    # 3. 调用意图识别
    route_result = intent_router.route(context=context, message=message.text)

    # 4. 寒暄类：返回固定回复，直接结束
    if isinstance(route_result, str):
        return Command(
            update={
                'previous_workflow': previous_workflow,
                'active_workflow': 'chit_chat',
                'messages': [AIMessage(content=route_result)],
            },
            goto=END,
        )

    # 5. 业务类：跳转到对应工作流
    return Command(
        update={
            'previous_workflow': previous_workflow,
            'active_workflow': route_result.intent,
        },
        goto=route_result.intent,
    )
```

要点：

- 意图识别返回两种结果：`str`（寒暄固定回复）或 `IntentResult`（业务意图），节点据此分叉。
- `Command` 一次性完成"更新状态 + 指定下一节点"，是动态路由的推荐写法。

### 2.4 提取最近一次 AI 消息（`find_final_ai_message`）

```python
def find_final_ai_message(messages: list[BaseMessage]) -> str:
    for message in reversed(messages[:-1]):   # 跳过最后一条用户消息
        if not isinstance(message, AIMessage):
            continue
        if message.tool_calls:                 # 跳过工具调用消息
            continue
        if not message.text:                   # 跳过空消息
            continue
        return message.text
    return ''
```

要点：反向遍历时**跳过工具调用消息**，只取"真正给用户看的文本"，避免把中间的工具调用过程喂给意图识别。

### 2.5 构建主图（`init_insurance_orchestrator`）

```python
async def init_insurance_orchestrator(checkpointer: AsyncPostgresSaver) -> CompiledStateGraph:
    graph_builder = StateGraph(InsuranceAgentState)

    # 注册节点：route 是函数，其余是子图
    graph_builder.add_node('route', route_node)

    insurance_agent = init_insurance_agent()              # 保险推荐子图
    graph_builder.add_node('recommendation_plan', insurance_agent)

    chit_chat_graph = ChitChat.init_chit_chat()           # 闲聊子图
    graph_builder.add_node('chit_chat', chit_chat_graph)

    graph_builder.add_node('claim', claim_node)
    graph_builder.add_node('human_handoff', human_handoff_node)
    graph_builder.add_node('fallback', fallback_node)

    # 连接边
    graph_builder.add_edge(START, 'route')
    graph_builder.add_edge('recommendation_plan', END)
    graph_builder.add_edge('chit_chat', END)
    graph_builder.add_edge('claim', END)
    graph_builder.add_edge('human_handoff', END)
    graph_builder.add_edge('fallback', END)

    return graph_builder.compile(checkpointer=checkpointer)
```

要点：

- 节点可以是**普通函数**（route/claim/human_handoff/fallback），也可以是**编译好的子图**（recommendation_plan/chit_chat）。
- `compile(checkpointer=checkpointer)` 传入数据库 checkpointer，主图和所有子图共享持久化。
- 注意该函数是 `async def`，调用时必须 `await`，否则拿到的是协程对象而不是编译好的图。

---

## 3. 意图识别

意图识别采用**规则 + 大模型**两级策略，既能秒回寒暄，又能准确识别复杂业务意图。

### 3.1 意图枚举

```python
Intent = Literal["chit_chat", "recommendation_plan", "claim", "human_handoff", "fallback"]
```

| 意图 | 含义 |
|------|------|
| `recommendation_plan` | 保险产品咨询、推荐、方案管理、投保咨询 |
| `claim` | 报案、理赔责任/材料/流程/进度 |
| `human_handoff` | 投诉、高风险或明确要求人工 |
| `chit_chat` | 与保险业务无关的普通聊天 |
| `fallback` | 无法判断 |

### 3.2 第一级：规则匹配寒暄

```python
SOCIAL_PATTERNS = {
    "greeting": (r"(你|您)?好(呀|啊|哦)?", r"嗨", r"哈喽", r"hello", r"hi", r"在吗"),
    "thanks":   (r"谢谢(你|您)?", r"多谢(你|您)?", r"感谢(你|您)?", r"辛苦了"),
    "goodbye":  (r"再见", r"拜拜", r"先这样", r"没事了"),
}

SOCIAL_RESPONSES = {
    "greeting": "您好，我是您的保险顾问，可以帮您咨询产品、推荐方案或办理理赔。",
    "thanks":   "不客气，后续有保险问题可以随时问我。",
    "goodbye":  "好的，后续需要帮助时随时联系我。",
}

def normalize_message(message: str) -> str:
    return re.sub(r"[\s，。！？、,.!?~～]", "", message).lower()

def match_social_intent(message: str) -> SocialIntent | None:
    normalized = normalize_message(message)
    for intent, patterns in SOCIAL_PATTERNS.items():
        if any(re.fullmatch(pattern, normalized) for pattern in patterns):
            return intent
    return None
```

要点：

- 先 `normalize_message` 去掉标点空格、转小写，再用 `re.fullmatch` 全匹配，避免误判。
- 命中寒暄直接返回固定回复，**不调大模型**，省一次 LLM 调用。

### 3.3 第二级：大模型结构化输出

```python
class IntentResult(BaseModel):
    intent: Intent = Field(..., description='本轮消息应该进入的工作流')
    reason: str = Field(..., description='判断该意图的理由')
```

用 `with_structured_output` 让 LLM 直接返回结构化对象，而不是自由文本：

```python
class IntentRouter:
    def __init__(self):
        model = init_chat_model(
            model=settings.llm.chat_model,
            model_provider='deepseek',
            api_key=settings.llm.api_key,
            extra_body={'thinking': {'type': 'disabled'}},
        )
        self.llm = model.with_structured_output(schema=IntentResult)
```

`route()` 是**同步方法**（内部用 `self.llm.invoke`），返回 `str | IntentResult`：

```python
def route(self, context: str, message: str) -> str | IntentResult:
    intent = match_social_intent(message)   # 1. 先规则
    if intent:
        return response_by_social_intent(intent)

    try:                                     # 2. 再大模型
        result = self.llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f'对话的上下文信息:{context}\n对话的用户消息:{message}'),
        ])
    except Exception as e:                   # 3. 异常兜底为 fallback
        result = IntentResult(intent='fallback', reason='无法识别用户意图')
    return result
```

要点：

- **结构化输出**保证 `intent` 一定是枚举里的合法值，避免自由文本不可控。
- 大模型识别异常时兜底为 `fallback`，保证主图不会因识别失败而崩溃。
- `thinking: disabled` 关闭推理模式，加快响应、减少 token。

---

## 4. 闲聊

闲聊做成一个**独立子图** `ChitChat`，带"闲聊次数限制"，防止用户一直闲聊占用资源。

### 4.1 子图状态（带计数）

```python
MAX_CHITCHAT_COUNT = 3

class ChitChatState(InsuranceAgentState):
    chit_chat_count: int  # 记录连续闲聊次数
```

### 4.2 闲聊节点逻辑

```python
def handle_chit_chat(self, state: ChitChatState) -> dict:
    chit_chat_count = state.get('chit_chat_count', 0)
    previous_workflow = state.get('previous_workflow', '')

    # 上一轮不是闲聊 → 重置计数
    if previous_workflow != 'chit_chat':
        chit_chat_count = 0

    # 连续闲聊达到上限 → 固定回复引导回业务
    if chit_chat_count >= MAX_CHITCHAT_COUNT:
        return {'messages': [AIMessage(
            content='我主要协助处理保险产品、投保和理赔咨询，请告诉我想办理或了解的事项。'
        )]}

    # 否则调用模型生成自然回复
    response = self.llm.invoke([
        SystemMessage(content=SYSTEM_MESSAGE),
        *state['messages'],   # 解包历史消息
    ])
    return {'chit_chat_count': chit_chat_count + 1, 'messages': [response]}
```

要点：

- 用 `previous_workflow` 判断"是否连续闲聊"，中间插入业务对话就清零重计。
- 达到上限后不调模型，直接引导回业务，节省成本。

### 4.3 构建子图

```python
def build(self) -> CompiledStateGraph:
    graph_builder = StateGraph(ChitChatState)
    graph_builder.add_node('chit_chat', self.handle_chit_chat)
    graph_builder.add_edge(START, 'chit_chat')
    graph_builder.add_edge('chit_chat', END)
    return graph_builder.compile(checkpointer=True)   # 使用父图的 checkpointer

@staticmethod
def init_chit_chat():
    return ChitChat().build()
```

要点：子图编译时 `checkpointer=True` 表示**复用父图的 checkpointer**，这样主图和子图的状态存到同一个持久化存储里。

---

## 5. 完善保险推荐 Agent

保险推荐是本项目的核心工作流，用 `create_agent`（LangChain 1.0 的 Agent API）构建，带工具、错误处理中间件、运行时上下文和人工确认。

### 5.1 创建 Agent

```python
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call

tools = [query_candidate_products, save_insurance_plan, query_product_clause]

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=True,                 # 使用父图 checkpointer
    context_schema=InsuranceAgentContext,  # 运行时上下文
    middleware=[handle_tool_errors],   # 工具错误处理中间件
)
```

要点：

- `create_agent` 会自动构建"LLM ↔ 工具"的 ReAct 循环，无需手写 `tool_node` 和路由。
- `context_schema` 声明运行时上下文类型，调用时通过 `context=` 传入。

### 5.2 运行时上下文（`context.py`）

```python
@dataclass(frozen=True)
class InsuranceAgentContext:
    user_id: int
```

- `frozen=True`：上下文创建后不可变，只提供外部信息，不存任务中间状态。
- 工具里通过 `ToolRuntime[InsuranceAgentContext]` 拿到 `runtime.context.user_id`，用于 `save_insurance_plan` 落库时知道方案属于谁。

### 5.3 三个工具（`tools.py`）

| 工具 | 作用 | 关键点 |
|------|------|--------|
| `query_candidate_products` | 查询候选保险产品 | 按分类/价格筛选，返回产品列表 |
| `save_insurance_plan` | 保存保险方案 | 保存前 `interrupt()` 人工确认 |
| `query_product_clause` | 查询产品条款 | RAG 检索 + 写引用溯源信息 |

#### ① 查询候选产品

```python
@tool
async def query_candidate_products(
    categories: list[Literal['critical_illness', 'medical', 'accident', 'life']],
    premium_min: Decimal | None = None,
    limit_per_category: int = 5,
) -> List[ProductToolResult]:
    async with AsyncSessionFactory() as session:
        products = await ProductService(session).list_candidates(categories, premium_min, limit_per_category)
    return [ProductToolResult.model_validate(p) for p in products]
```

要点：返回类型用 **Pydantic 模型** `ProductToolResult` 详细描述每个字段含义，能显著提升模型调用工具的准确性。

#### ② 保存方案 + 人工确认（HITL）

```python
@tool
async def save_insurance_plan(data: InsurancePlanCreate, runtime: ToolRuntime[InsuranceAgentContext]) -> dict:
    decision = interrupt({
        "plan": data.model_dump(mode="json"),
        "confirm_info": "是否确认保存这份保险推荐方案？",
        "action": ["approve", "reject"],
    })
    if decision.get("action") != "approve":
        return {"message": f"用户取消保存保险方案, 原因:{decision.get('reject_reason')}"}

    async with AsyncSessionFactory() as session:
        plan_id = await InsurancePlanService(session).create_plan(user_id=runtime.context.user_id, data=data)
    return {'plan_id': str(plan_id), 'message': '保险方案保存成功'}
```

`interrupt()` 是 human-in-the-loop 的核心：

1. 工具执行到 `interrupt()` 时**暂停**，把 `payload` 抛给上层。
2. 后端读取中断信息，通过 SSE 发给前端展示"确认/取消"按钮。
3. 用户点击后，前端把 `decision`（如 `{"action": "approve"}`）发回后端。
4. 后端用 `Command(resume=decision)` 恢复，工具拿到 `decision` 继续执行。

#### ③ 查询条款 + 引用溯源

```python
@tool
async def query_product_clause(query: str, product_id: int) -> str:
    chunks = await rag_retriever.retrieve(query, product_id, top_k=5)
    if not chunks:
        return "没有查询到相关保险条款。"

    sources = {
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for i, chunk in enumerate(chunks, start=1)
    }

    # 把引用信息写到自定义事件流
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    return json.dumps(sources, ensure_ascii=False)
```

**引用溯源的完整链路**：

```mermaid
graph LR
    A["工具检索条款"] --> B["get_stream_writer 写<br/>additional_info 事件"]
    B --> C["后端 custom 事件<br/>转发 additional_info"]
    C --> D["前端根据 [ref-001] 标记<br/>替换成可点击引用"]
```

- 工具给每个检索结果编号 `ref-001`、`ref-002`…，用 `get_stream_writer()` 通过**自定义事件**把 `sources` 发给前端。
- `SYSTEM_PROMPT` 要求模型在回答中紧跟 `[ref-001]` 这样的标记，前端据此把标记替换成可点击的引用按钮。
- 后端同时用 `aupdate_state` 把 `additional_info` 持久化到 state，实现多轮引用溯源。

### 5.4 工具错误处理中间件

```python
@wrap_tool_call
async def handle_tool_errors(request: ToolCallRequest, handler: Callable) -> ToolMessage | Command:
    try:
        return await handler(request)           # 正常调用工具
    except GraphBubbleUp:
        raise                                    # 工具中断必须向外抛
    except Exception as e:
        return ToolMessage(
            content=f'工具执行失败:{str(e)}',
            tool_call_id=request.tool_call['id'],
        )
```

要点：

- `@wrap_tool_call` 包裹每个工具调用，统一捕获异常。
- **关键**：`GraphBubbleUp`（`interrupt()` 触发的异常）必须 `raise` 重新抛出，否则中断会被当成普通错误吞掉，导致"确认/取消"按钮失效。
- 其他异常转成 `ToolMessage` 喂回模型，让模型能感知并调整，而不是整个流程崩溃。

### 5.5 SSE 流式服务（`chat/service.py`）

后端用 `astream_events(..., version="v3")` 消费事件流，手动解析三类事件：

```python
stream = await self.agent.astream_events(
    _input, config=_config, version="v3",
    context=_context,
    transformers=[CustomTransformer],   # 提取 get_stream_writer() 的自定义数据
)

async for event in stream:
    method = event['method']

    if method == 'messages':                       # ① 消息流
        data = event['params']['data'][0]
        if isinstance(data, AIMessage):
            yield ServerSentEvent(data=data.content, event="message")
        elif data.get('delta') and data['delta'].get('text'):
            yield ServerSentEvent(data=data['delta'].get('text'), event="message")
        elif data.get('event') == 'message-start' and data.get('id'):
            final_message_id = data.get('id')      # 记录消息 id，用于关联引用

    if method == 'custom':                         # ② 自定义事件（引用溯源）
        data = event["params"]["data"]
        if isinstance(data, dict) and data.get("type") == "additional_info":
            additional_info = data.get("data", {})
            yield ServerSentEvent(data=additional_info, event="additional_info")

# ③ 中断事件（人工确认）
interrupts = await stream.interrupts()
if interrupts:
    for interrupt in interrupts:
        yield ServerSentEvent(data=interrupt.value, event="interrupt")

# ④ 引用信息持久化到 state
if final_message_id and additional_info:
    await self.agent.aupdate_state(
        _config,
        {"additional_info": {final_message_id: additional_info}},
    )

# ⑤ 结束标识
yield ServerSentEvent(data="[DONE]", event="done")
```

要点：

- `method` 有 `messages`（对话）、`custom`（`get_stream_writer` 数据）、以及流结束后的 `stream.interrupts()`（人工确认中断）。
- `final_message_id` 用于把本轮引用信息关联到具体某条 AI 消息，配合 state 里的 `additional_info` 实现"引用溯源"。
- 请求分两种：普通消息 `{'messages': [HumanMessage(...)]}`，用户决策 `Command(resume=request.decision)`。

---

## 6. 踩坑记录

今天调试中遇到并解决的几个典型问题：

### 6.1 同步方法不要 `await`

```python
# 错误：route 是同步方法，await 一个 str 会报
# TypeError: object str can't be used in 'await' expression
result = await intent_router.route(context=context, message=message)

# 正确：直接调用
result = intent_router.route(context=context, message=message)
```

判断依据：`route` 是 `def` 而非 `async def`，且内部用的是 `invoke` 而非 `ainvoke`。

### 6.2 async 函数调用必须 `await`

```python
# 错误：init_insurance_orchestrator 是 async def，不加 await 拿到协程对象
app.state.agent = init_insurance_orchestrator(checkpointer=checkpointer)

# 正确
app.state.agent = await init_insurance_orchestrator(checkpointer=checkpointer)
```

否则后续 `agent.aget_state()` 会报 `AttributeError: 'coroutine' object has no attribute 'aget_state'`。

### 6.3 中断事件必须在流结束后主动读取

`interrupt()` 触发的信息**不会**通过 `custom` 事件出来，必须用 `stream.interrupts()` 读取并单独发 `interrupt` SSE 事件。漏掉这步，前端就收不到"确认/取消"按钮。

### 6.4 变量名一致性

`_config` 与 `config` 一字之差就会 `NameError: name 'config' is not defined`。同一个配置对象要贯穿 `astream_events` 和 `aupdate_state` 全程使用。

### 6.5 工具中断异常不能吞

`interrupt()` 底层抛 `GraphBubbleUp`，错误处理中间件里必须 `raise` 重抛，否则中断被当成普通异常捕获，确认/取消流程失效。

---

## 总结

| 模块 | 文件 | 职责 |
|------|------|------|
| 状态定义 | `agents/schemas.py` | `InsuranceAgentState`、意图枚举、引用 reducer |
| 运行时上下文 | `agents/context.py` | `InsuranceAgentContext`（user_id） |
| 主图 | `agents/orchestrator.py` | 意图路由 + 各工作流子图编排 |
| 意图识别 | `agents/intent_router.py` | 规则寒暄 + LLM 结构化输出 |
| 闲聊 | `agents/chitchat.py` | 闲聊子图 + 次数限制 |
| 保险推荐 | `agents/insurance_advisor.py` | `create_agent` 推荐子图 |
| 工具 | `agents/tools.py` | 查产品 / 存方案（中断）/ 查条款（引用） |
| 流式服务 | `modules/chat/service.py` | v3 事件流解析 + SSE 输出 |

一句话概括：**主图负责"认意图、分发"，子图负责"干具体活"，checkpointer 管记忆，interrupt 管人工确认，additional_info 管引用溯源。**
