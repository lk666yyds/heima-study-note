# 构建复杂的保险条款知识库，实现基于 RAG 的检索问答

## 一、思路分析

### 1.1 问题背景

保险条款 PDF 结构复杂：小节多以**表格形式**存在，且包含**多级标题**（章 / 条 / 款）。直接用解析器解析会得到错乱的 Markdown，无法直接用于检索和问答。

### 1.2 核心设计：父子分块（Parent-Child Chunking）

```
PDF 条款
   │  MinerU 解析（Precision 模式）
   ▼
错乱的 Markdown
   │  LLM 优化（修正标题层级与编号）
   ▼
规范的 Markdown
   │  MarkdownHeaderTextSplitter（结构感知切分）
   ▼
父块（一个章节一大块，信息完整）──────────► 存入 PG 数据库
   │  RecursiveCharacterTextSplitter（递归切分）
   ▼
子块（500 字小块，精确定位）──────────────► 存入 Milvus 向量库
```

**为什么要拆成父子两层？**

- **子块**：小块向量化后，检索精度高，能精确定位到「哪个小片段相关」。
- **父块**：信息完整，给大模型提供完整章节上下文，避免回答片段化。

检索时：**用子块精确定位 → 回到父块拿完整上下文**，兼顾检索精度与上下文完整性。

### 1.3 检索策略：混合检索 + 重排序

- **稠密向量（dense）**：Qwen embedding 模型生成，语义匹配。
- **稀疏向量（sparse）**：BM25 中文分词，关键词匹配。
- **重排序（rerank）**：cross-encoder 模型（qwen3.7-text-rerank）对粗召回结果精排，让最相关的排前面。

### 1.4 存储分离

| 数据 | 存储位置 | 用途 |
|------|----------|------|
| 父块（章节原文） | PG 数据库（`parent_chunks` 表） | 提供完整上下文 |
| 子块（小块向量） | Milvus 向量库（`insurance_collection`） | 向量检索定位 |

---

## 二、构建知识库

### 2.1 整体流程

`app/rag/pipeline.py` 中的 `RAGPipeline.ingest_and_store()` 分四步：

```python
async def ingest_and_store(self, product: Product):
    # 1. 加载并优化文档
    markdown = await self._load_and_optimize(product.clause_name)
    # 2. 对文档进行拆分
    parent_chunks, child_chunks = await self._chunk(markdown, product)
    # 3. 子块数据存入到向量数据库
    await self._save_child_chunks(product.id, child_chunks)
    # 4. 父块数据存储到PG数据中
    await self._save_parent_chunks(product.id, parent_chunks)
```

### 2.2 文档解析与优化

**解析**：用 MinerU 客户端解析 PDF（Precision 模式需要 Token）。

```python
self._minerU = MinerU(settings.rag.mineru_token)  # 构造函数中初始化
result = self._minerU.extract(str(file_path))     # 得到 result.markdown
```

**优化**：用 LLM 把错乱的 Markdown 修正为格式正确的内容。Prompt 要点：

- 标题等级从 1 级开始逐层增加，目录和文档名不计入标题等级
- 不输出正文开始之前的部分
- 只输出 Markdown 正文，不要解释或代码围栏
- 不修改保险条款原文

```python
self._llm = init_chat_model(
    "deepseek-v4-flash",
    api_key=settings.llm.api_key,
    extra_body={'thinking': {'type': 'disabled'}},
    max_tokens=100000,
)
response = self._llm.invoke([
    {"role": "system", "content": MARKDOWN_OPTIMIZATION_PROMPT},
    {"role": "user", "content": result.markdown},
])
return response.text
```

### 2.3 父子分块

**父块：Markdown 结构感知切分**

```python
self._parent_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4"),
    ],
    strip_headers=True,  # 去除标题（后期手动拼回）
)
```

**子块：递归字符切分**

```python
self._child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # 每块最多 500 字符
    chunk_overlap=50,      # 相邻块重叠 50 字符
    separators=["\n\n", "\n", "。", "；", ";", "，", ","],  # 优先按语义边界断句
    keep_separator="end",  # 断点符号保留在上一块末尾
)
```

**关键逻辑：提取章节路径**

```python
for section in sections:
    # section.metadata 形如 {"h1": "第一章", "h2": "第一条", ...}
    section_path = list(section.metadata.values())  # ["第一章", "第一条", ...]

    parent_chunk = ParentChunk(
        id=uuid4(),
        product_id=product.id,
        clause_name=product.clause_name,
        section_path=section_path,
        content=section.page_content,
    )

    section_child_chunks = self._child_splitter.split_documents([section])
    for child_chunk in section_child_chunks:
        child_chunk.metadata = {
            'parent_id': str(parent_chunk.id),  # 关联父块
            'product_id': product.id,           # 关联产品
        }
        # 把章节路径拼回子块正文，还原丢失的标题
        child_chunk.page_content = '\n'.join(section_path) + '\n' + child_chunk.page_content
```

> 说明：因为 `strip_headers=True`，切分时标题被从正文删掉了，所以要用 `section_path` 手动拼回，让子块知道自己属于哪一章哪一条。

### 2.4 数据存储

**父块数据模型**（`app/rag/models.py`，存 PG）：

```python
class ParentChunk(Base, CreateAtMixin):
    __tablename__ = "parent_chunks"
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    product_id: Mapped[int] = mapped_column(BigInteger)
    clause_name: Mapped[str] = mapped_column(String(300))
    section_path: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    content: Mapped[str] = mapped_column(Text)
```

**子块存入 Milvus**（`_save_child_chunks`）：

```python
# 删除旧文档
self._vector_store.delete(expr=f"product_id=={product_id}")
# 分批（每批 20 条）写入
batch_documents = [child_chunks[i:i+20] for i in range(0, len(child_chunks), 20)]
for batch in batch_documents:
    self._vector_store.add_documents(batch)
```

**向量库配置**（`app/rag/__init__.py`）：

```python
_embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024)
_vector_store = Milvus(
    embedding_function=_embeddings,           # 稠密向量模型
    collection_name="insurance_collection",
    builtin_function=BM25BuiltInFunction(     # 稀疏向量（BM25 中文分词）
        analyzer_params={"type": "chinese"}
    ),
    vector_field=["dense", "sparse"],         # 混合检索字段
    connection_args={"uri": settings.rag.milvus_url},
    auto_id=True,
)
```

### 2.5 执行入口

`scripts/ingest_rag.py`：

```python
async def main():
    vector_store = create_vector_store()
    pipeline = RAGPipeline(vector_store)
    try:
        products = await find_all_products()
        for index, product in enumerate(products, start=1):
            await pipeline.ingest_and_store(product)  # 逐个产品构建
    finally:
        pipeline.close()
        vector_store.client.close()
        await close_database()
```

---

## 三、检索

### 3.1 检索流程

`app/rag/retriever.py` 中的 `ParentChunkRetriever.retrieve()` 分四步：

```python
async def retrieve(self, query, product_id, top_k) -> list[ParentChunk]:
    # 1. 混合检索子块（dense + sparse + rerank 精排）
    child_chunks = self._vector_store.similarity_search(
        query=query,
        k=top_k,
        fetch_k=2 * top_k,                     # 先粗召回 2 倍候选
        expr=f'product_id == {product_id}',     # 只在该产品范围内找
        reranker=create_ranker([query]),        # 精排
    )

    # 2. 提取父块 id（去重、保持相关性顺序）
    parent_ids = list(
        dict.fromkeys(
            [child_chunk.metadata['parent_id'] for child_chunk in child_chunks]
        )
    )
    if not parent_ids:
        return []

    # 3. 按 id 去 PG 查父块完整内容
    async with AsyncSessionFactory() as session:
        repository = ParentChunkRepository(session)
        parent_chunks = await repository.find_by_ids(parent_ids)

    # 4. 按子块相关性顺序重排返回
    parent_chunk_dict = {str(c.id): c for c in parent_chunks}
    return [parent_chunk_dict[pid] for pid in parent_ids]
```

**关键点**：

- `fetch_k = 2 * top_k`：先多召回一倍候选，rerank 精排后再取前 `top_k`，提高质量。
- `expr`：过滤条件，保证检索结果只属于指定产品（向量库里混着多产品条款）。
- `dict.fromkeys(...)`：去重且保序的惯用写法（多个子块可能属于同一父块）。
- 最后建 `id → 父块` 字典重排：因为 SQL `IN` 查询返回顺序不保证与传入一致，而 `parent_ids` 顺序代表相关性高低。

### 3.2 重排序函数

```python
def create_ranker(queries: list[str]):
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",               # cross-encoder 模型 rerank
            "provider": "ali",
            "model_name": "qwen3.7-text-rerank",
            "queries": queries,
            "max_client_batch_size": 5,
        },
    )
```

### 3.3 应用层集成

`app/agents/tools.py` 中的 `query_product_clause` 工具，供 Agent 调用：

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

    # 把引用来源写到自定义事件（前端可展示引用）
    writer = get_stream_writer()
    writer({"type": "additional_info", "data": sources})

    return json.dumps(sources, ensure_ascii=False)
```

---

## 四、总结

整个 RAG 系统可概括为两条线：

**写入线（构建知识库）**：

```
PDF → MinerU 解析 → LLM 优化 → 父块(结构切分) + 子块(递归切分)
                                   ↓                    ↓
                              PG(parent_chunks)    Milvus(子块向量)
```

**读取线（检索问答）**：

```
query → 混合检索子块(带 rerank 精排) → 提取父块 id(去重保序)
      → PG 查父块完整内容 → 按相关性顺序返回父块 → 交给 LLM 回答
```

**核心优势**：

1. 父子分块：子块保证检索精度，父块保证上下文完整。
2. 混合检索 + 重排序：语义与关键词兼顾，精排提升排序质量。
3. 存储分离：向量库负责「找到在哪」，关系库负责「拿到全文」。
4. 章节路径：让每个片段都能追溯自己在条款中的层级位置，回答可准确引用。
