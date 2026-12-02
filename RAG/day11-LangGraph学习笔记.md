# LangGraph 学习笔记

> 日期：2026-12-01
> 来源：`day11` 三个 notebook（01-基本概念 / 02-基础LLM调用工作流 / 03-Workflow工作流编排模式）

---

## 目录

1. [认识 LangGraph](#1-认识-langgraph)
2. [基本概念](#2-基本概念)
3. [LangGraph 构建 Agent](#3-langgraph-构建-agent)
4. [Workflow（工作流编排模式）](#4-workflow工作流编排模式)

---

## 1. 认识 LangGraph

### 1.1 是什么

LangGraph 是 LangChain 生态里的**图编排框架**，用来把 LLM 调用、工具调用、条件分支等"步骤"组织成一张**有向图（Graph）**，从而构建可控、可复用、可观测的 Agent 和工作流。

### 1.2 核心思想

把应用拆成 **节点（Node）+ 边（Edge）**：

- **Node**：一个处理步骤（一段函数逻辑），如"调用 LLM"、"执行工具"、"识别意图"。
- **Edge**：节点之间的连接，决定**执行顺序和数据流向**。
- **State**：在节点之间流转的**共享状态**（类似全局上下文）。

```mermaid
graph LR
    START --> node1
    node1 --> node2
    node2 --> END
```

### 1.3 为什么用 LangGraph

| 特性 | 说明 |
|------|------|
| 可控 | 显式定义每一步走向，不像 Agent 黑盒 |
| 可循环 | 支持 LLM ↔ 工具 的 ReAct 循环 |
| 有状态 | 通过 checkpointer 支持多轮记忆 |
| 可观测 | 能画出工作流图、流式输出、时间旅行 |

### 1.4 常用依赖

```python
from langgraph.graph import StateGraph, MessagesState  # 核心
from langgraph.constants import START, END              # 虚拟入口/出口节点
from langgraph.graph.message import add_messages         # 消息追加 reducer
from langgraph.checkpoint.memory import InMemorySaver    # 内存检查点（记忆）
from langgraph.prebuilt import ToolNode, tools_condition # 预定义工具节点/路由
from langgraph.types import Command                      # 动态路由
```

---

## 2. 基本概念

### 2.1 State（状态）

State 是图里**所有节点共享的数据结构**，用 `TypedDict` 定义。

```python
class SimpleState(TypedDict):
    name: str
    greeting: str
```

**Reducer（归约器）**：决定多个节点同时写同一字段时如何合并。

#### ① 默认 Reducer：直接覆盖

没有特别声明时，后写的值**覆盖**先写的值。

```python
class DefaultReducerState(TypedDict):
    val: str   # 默认覆盖：node_2 会覆盖 node_1 的写入
```

#### ② 自定义 Reducer：累加/合并

用 `Annotated[类型, reducer]` 指定合并规则：

```python
from operator import add
from typing import Annotated

class CustomReducerState(TypedDict):
    nodes: Annotated[list[str], add]                  # 用 + 拼接列表
    # 等价写法：
    # nodes: Annotated[list[str], lambda old, new: old + new]
```

- `add`（来自 `operator`）≈ `lambda old, new: old + new`，对 list 是拼接、对数字是相加。
- `add_messages`（来自 LangGraph）专门用于**追加对话消息**。

### 2.2 Node（节点）

节点就是**接收 state、返回 state 部分更新**的普通函数：

```python
def greet_node(state: SimpleState):
    print(f"receiving name: {state['name']}")
    return {"greeting": f"Hello, {state['name']}!"}
```

- 入参：当前 state。
- 返回值：一个 dict，只写要更新的字段，会被按 Reducer 规则合并回 state。

### 2.3 Edge（边）

#### ① Normal Edge（普通边）

固定顺序连接，`START` / `END` 是虚拟入口/出口：

```python
graph_builder.add_edge(START, "node_a")
graph_builder.add_edge("node_a", "node_b")
```

多个节点指向同一后继时，会**并行执行**，需要 Reducer 合并结果：

```
      ┌──> b ───┐
a ────┤          ├────> d
      └──> c ───┘
```

#### ② Conditional Edge（条件边）

用 `add_conditional_edges` + 路由函数，**根据 state 动态选路**：

```python
def score_router(state: ScoreState) -> Literal['pass_node', 'fail_node']:
    return "pass_node" if state["score"] >= 60 else "fail_node"

graph_builder.add_conditional_edges('score_node', score_router)
```

路由函数返回的是**节点名**（不是函数名）。

#### ③ Command 实现条件分支

节点直接返回 `Command`，同时完成"更新状态 + 指定下一节点"：

```python
def score_node(state) -> Command[Literal['pass_node', 'fail_node']]:
    score = int(input('请输入考试分数'))
    goto = 'pass_node'
    if score < 60:
        goto = 'fail_node'
    return Command(update={"score": score}, goto=goto)
```

`Command` 的三种能力：`update`（更新状态）、`goto`（指定下一节点）、`resume`/`graph`（控制执行流，进阶用）。

### 2.4 Graph 生命周期（五步）

```python
graph_builder = StateGraph(MyState)      # ① 注册 State，初始化 Builder
graph_builder.add_node("name", func)      # ② 注册 Node
graph_builder.add_edge(START, "name")     # ③ 注册 Edge（含条件边）
graph = graph_builder.compile()           # ④ 编译成可执行图
result = graph.invoke({"key": value})     # ⑤ 调用
```

---

## 3. LangGraph 构建 Agent

### 3.1 基础 LLM 调用工作流

最小可运行示例：一个节点调一次 LLM。

```python
from langchain.chat_models import init_chat_model

llm = init_chat_model('deepseek-v4-flash', extra_body={'thinking': {'type': 'disabled'}})

class SimpleAgentState(TypedDict):
    user_input: str
    result: str

def call_llm(state: SimpleAgentState):
    response = llm.invoke(state['user_input'])
    return {'result': response.text}

builder = StateGraph(SimpleAgentState)
builder.add_node('llm', call_llm)
builder.add_edge(START, 'llm')
builder.add_edge('llm', END)
graph = builder.compile()

graph.invoke({'user_input': '你好', 'result': ''})
```

### 3.2 消息历史（messages）

用消息列表承载多轮对话。

#### ① 自定义：`add_messages` reducer

```python
from langgraph.graph.message import add_messages

class MessageAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
```

#### ② 直接用内置 `MessagesState`

`MessagesState` 内部已定义好 `messages: Annotated[list[AnyMessage], add_messages]`，可直接用：

```python
from langgraph.graph import StateGraph, MessagesState

graph_builder = StateGraph(MessagesState)
```

**常用消息类型**：`SystemMessage`（设定人设）、`HumanMessage`（用户）、`AIMessage`（模型）、`ToolMessage`（工具结果）。

### 3.3 会话记忆（checkpointer）

`compile(checkpointer=InMemorySaver())` 让图**在每个节点后自动保存状态快照**，用 `thread_id` 区分不同会话：

```python
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig

graph = builder.compile(checkpointer=InMemorySaver())

config = RunnableConfig(configurable={'thread_id': 'thread_1'})

graph.invoke({"messages": [HumanMessage(content='你好,我是小团团')]}, config=config)
graph.invoke({"messages": [HumanMessage(content='我是谁?')]}, config=config)  # 能记得
```

- **相同 thread_id** = 同一会话，能拿到之前的记忆。
- `InMemorySaver` 存内存，**程序结束即丢**；生产环境换成数据库/Redis 等持久化 saver。

### 3.4 Streaming（流式输出）

用 `stream_events(..., version='v3')` 逐字输出：

```python
stream = graph.stream_events({"messages": messages}, config=config, version='v3')
for message in stream.messages:
    for text in message.text:
        print(text, end='', flush=True)
```

### 3.5 带工具调用的 Agent（ReAct 循环）

核心：LLM 判断要不要用工具 → 用工具 → 把结果喂回 LLM → 循环直到出最终答案。

#### Step 1：定义工具（`@tool`）

```python
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取城市天气"""
    weather_data = {"北京": "晴天 25度", "上海": "多云 28度"}
    return weather_data.get(city, f"未找到{city}的天气信息")

tools = [get_weather]
tools_by_name = {t.name: t for t in tools}  # 名字→工具 映射，便于查找
```

#### Step 2：绑定工具到模型

```python
model_with_tools = model.bind_tools(tools)
```

#### Step 3：定义 LLM 节点和工具节点

```python
def llm_node(state):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def tool_node(state):
    message = state['messages'][-1]     # 取 AI 带工具调用的消息
    messages = []
    for tool_call in message.tool_calls:
        _name = tool_call['name']
        _args = tool_call['args']
        _id = tool_call['id']
        result = tools_by_name[_name].invoke(_args)     # 真正执行工具
        messages.append(ToolMessage(content=result, tool_call_id=_id))
    return {'messages': messages}
```

#### Step 4：路由函数

```python
def should_continue(state) -> Literal["tools", END]:
    last_message = state["messages"][-1]
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "tools"   # 有工具调用 → 去工具节点
    return END           # 无 → 结束
```

- `hasattr(obj, 'attr')`：判断对象是否有某属性（防 `AttributeError`）。
- `and last_message.tool_calls`：属性存在且**非空**才算有调用。

#### Step 5：组装成循环图

```python
graph_builder.add_node("llm", llm_node)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "llm")
graph_builder.add_conditional_edges("llm", should_continue)
graph_builder.add_edge("tools", "llm")   # 工具执行后回到 LLM，形成循环
```

#### 预定义写法（简化）

LangGraph 提供现成的 `ToolNode` 和 `tools_condition`，可省去手写 `tool_node` 和 `should_continue`：

```python
from langgraph.prebuilt import ToolNode, tools_condition

graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_conditional_edges("llm", tools_condition)
```

### 3.6 Runtime Context（运行时上下文，了解）

给节点注入**运行时配置**（非对话数据），如开关、参数：

```python
from dataclasses import dataclass
from langgraph.runtime import Runtime

@dataclass
class ContextSchema:
    thinking: str = 'enabled'

def call_llm(state, runtime: Runtime[ContextSchema]):
    response = llm.invoke(state['messages'],
        extra_body={'thinking': {'type': runtime.context.thinking}})
    return {'messages': [response]}

graph_builder = StateGraph(MessagesState, context_schema=ContextSchema)
# 调用时传入 context
graph.invoke({"messages": messages}, context=ContextSchema(thinking='disabled'))
```

---

## 4. Workflow（工作流编排模式）

### 4.1 路由（Routing）

**一个入口，按意图分发到不同处理节点**。典型三步：

1. 定义 State（在 `MessagesState` 基础上加 `intent` 字段）。
2. 写"意图识别节点" + "意图路由函数"。
3. 用 `add_conditional_edges` 分发。

```python
class IntentState(MessagesState):
    intent: str

def intent_node(state: IntentState):
    result = llm.invoke(f'''
    请识别用户意图，只输出意图名称，可选[chat, weather, translate]
    user_query:{state['messages'][-1].content}
    ''')
    return {'intent': result.text}

def intent_router(state: IntentState) -> Literal['chat', 'weather', 'translate']:
    return state['intent']

builder = StateGraph(IntentState)
builder.add_node('intent', intent_node)
builder.add_node('weather', weather_node)
builder.add_node('chat', chat_node)
builder.add_node('translate', translate_node)

builder.add_edge(START, 'intent')
builder.add_conditional_edges('intent', intent_router)   # 按意图分发
builder.add_edge('weather', END)
builder.add_edge('chat', END)
builder.add_edge('translate', END)
```

### 4.2 子图嵌套（Subgraphs）

把一个**完整的 Agent 当作父图里的一个节点**，实现复杂能力的模块化复用。

#### ① 直接嵌入（推荐）

用 `create_agent` 造一个子 Agent，直接注册为节点：

```python
from langchain.agents import create_agent

weather_agent = create_agent(llm, tools)   # 自带工具循环的完整 Agent

builder.add_node('weather', weather_agent)  # 直接当节点嵌入
```

#### ② 包装调用（了解）

手动在节点里调用子 Agent：

```python
def weather_node(state: IntentState):
    response = weather_agent.invoke({'messages': [state['messages'][-1]]})
    return {'messages': [response['messages'][-1]]}
```

---

## 总结：一张图记住核心

```mermaid
graph TD
    A[认识 LangGraph] --> B[基本概念]
    B --> C[构建 Agent]
    C --> D[Workflow 编排]

    B --> B1[State: TypedDict + Reducer]
    B --> B2[Node: 函数]
    B --> B3[Edge: 普通/条件/Command]

    C --> C1[基础 LLM 调用]
    C --> C2[消息历史 MessagesState]
    C --> C3[会话记忆 checkpointer]
    C --> C4[工具调用 ReAct 循环]

    D --> D1[路由 Routing]
    D --> D2[子图嵌套 Subgraphs]
```

**关键 API 速查**：

| 操作 | API |
|------|-----|
| 初始化图 | `StateGraph(State)` |
| 注册节点 | `add_node(name, func)` |
| 普通边 | `add_edge(a, b)` |
| 条件边 | `add_conditional_edges(a, router)` |
| 编译 | `compile(checkpointer=...)` |
| 运行 | `invoke(state, config=...)` / `stream_events(...)` |
| 动态路由 | 返回 `Command(update=..., goto=...)` |
| 消息合并 | `Annotated[list, add_messages]` 或 `MessagesState` |
