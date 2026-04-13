# RAG核心模块技术文档

## 概述

本文档详细介绍智扫通机器人智能客服系统中的RAG（检索增强生成）核心模块，包括`vector_store.py`和`rag_service.py`两个核心文件的实现原理、技术架构和使用指南。

## 目录

- [模块概述](#模块概述)
- [技术架构](#技术架构)
- [VectorStoreService详解](#vector_storeservice详解)
- [RagSummarizeService详解](#rag_summarize_service详解)
- [集成使用](#集成使用)
- [配置说明](#配置说明)
- [性能优化](#性能优化)
- [最佳实践](#最佳实践)
- [常见问题](#常见问题)
- [扩展开发](#扩展开发)

---

## 模块概述

### RAG技术简介

RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合了信息检索和文本生成的AI技术，通过以下步骤为用户提供准确、专业的回答：

1. **检索阶段**: 在知识库中搜索与用户查询相关的文档
2. **增强阶段**: 将检索到的文档作为上下文信息
3. **生成阶段**: 基于上下文生成准确、专业的回答

### 核心优势

- **准确性**: 基于真实资料生成回答，避免模型幻觉
- **专业性**: 利用领域知识库提供专业解答
- **可追溯**: 回答基于具体文档，可追溯来源
- **可更新**: 知识库可随时更新，保持信息时效性

### 模块职责

#### VectorStoreService
- 向量数据库管理
- 文档加载与向量化
- 语义检索服务
- MD5去重机制

#### RagSummarizeService
- RAG流程编排
- 上下文构建
- 提示词管理
- 模型推理调用

---

## 技术架构

### 系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    应用层 (Agent/Web)                        │
│                  ReactAgent / Streamlit                      │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    RAG服务层                                  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │           RagSummarizeService                         │  │
│  │  - 检索编排                                           │  │
│  │  - 上下文构建                                         │  │
│  │  - 提示词生成                                         │  │
│  │  - 模型推理                                           │  │
│  └──────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    向量存储层                                 │
│  ┌──────────────────────────────────────────────────────┐  │
│  │           VectorStoreService                           │  │
│  │  - 文档加载                                           │  │
│  │  - 文本分块                                           │  │
│  │  - 向量化存储                                         │  │
│  │  - 语义检索                                           │  │
│  └──────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    基础设施层                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  ChromaDB    │  │  嵌入模型    │  │  文件系统    │      │
│  │  向量数据库   │  │  Embedding   │  │  PDF/TXT    │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

### 数据流程图

```
用户查询
    ↓
┌─────────────────────────────────────────┐
│  RagSummarizeService.rag_summarize()    │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  VectorStoreService.get_retriever()     │
│  - 获取检索器                            │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  向量检索                                 │
│  - 查询向量化                            │
│  - 相似度计算                            │
│  - 返回Top-K文档                         │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  上下文构建                               │
│  - 文档格式化                            │
│  - 添加编号和元数据                      │
│  - 构建结构化上下文                      │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  提示词生成                               │
│  - 加载RAG提示词模板                     │
│  - 填充用户查询                          │
│  - 填充参考上下文                        │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  模型推理                                 │
│  - 调用语言模型                          │
│  - 基于上下文生成回答                    │
│  - 遵循约束条件                          │
└─────────────────────────────────────────┘
    ↓
最终回答
```

---

## VectorStoreService详解

### 类概述

`VectorStoreService`是向量存储服务的核心类，负责文档的向量化存储、检索和管理，是RAG系统的基础设施。

### 核心组件

#### 1. 向量数据库初始化

```python
def __init__(self):
    self.vector_store = Chroma(
        collection_name=chroma_conf["collection_name"],
        embedding_function=embed_model,
        persist_directory=chroma_conf["persist_directory"],
    )
```

**参数说明**:

| 参数 | 说明 | 配置示例 |
|------|------|----------|
| `collection_name` | 向量集合名称 | "robot_knowledge" |
| `embedding_function` | 嵌入模型 | text-embedding-v4 |
| `persist_directory` | 持久化目录 | "chroma_db" |

**工作原理**:
- 创建或连接ChromaDB向量数据库
- 指定嵌入模型用于文本向量化
- 设置持久化存储路径

#### 2. 文档分块器

```python
self.spliter = RecursiveCharacterTextSplitter(
    chunk_size=chroma_conf["chunk_size"],
    chunk_overlap=chroma_conf["chunk_overlap"],
    separators=chroma_conf["separators"],
    length_function=len,
)
```

**分块策略**:

```
原始文本: "扫地机器人很智能。它可以自动清洁。它还能避障。它支持APP控制。"

分块配置:
- chunk_size: 20
- chunk_overlap: 5
- separators: ["。", "，", " "]

分块结果:
  块1: "扫地机器人很智能。它可以自动清洁。"
  块2: "它可以自动清洁。它还能避障。"  # 重叠5字符
  块3: "它还能避障。它支持APP控制。"
```

**配置参数**:

| 参数 | 说明 | 推荐值 | 影响 |
|------|------|--------|------|
| `chunk_size` | 每块最大字符数 | 500-1000 | 太大降低精度，太小增加计算量 |
| `chunk_overlap` | 块间重叠字符数 | 50-100 | 保持上下文连续性 |
| `separators` | 分隔符优先级列表 | ["\n\n", "\n", "。", "！"] | 影响分块质量 |

### 核心方法

#### 1. get_retriever() - 检索器获取

```python
def get_retriever(self):
    return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})
```

**功能**: 创建向量检索器，用于语义搜索

**参数**:
- `k`: 返回最相似的前k个结果

**使用示例**:
```python
retriever = vs.get_retriever()
results = retriever.invoke("扫地机器人故障")
```

#### 2. load_document() - 文档加载

这是最复杂的方法，实现了完整的文档处理管道：

```
文件扫描 → MD5检查 → 文档加载 → 文本分块 → 向量化 → 存储 → MD5记录
```

**详细流程**:

##### 步骤1: 文件扫描
```python
allowed_files_path: list[str] = listdir_with_allowed_type(
    get_abs_path(chroma_conf["data_path"]),
    tuple(chroma_conf["allow_knowledge_file_type"]),
)
```

**功能**: 扫描指定目录，获取允许的文件列表

**支持的格式**: `.pdf`, `.txt`

##### 步骤2: MD5去重检查
```python
def check_md5_hex(md5_for_check: str):
    if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
        open(get_abs_path(chroma_conf["md5_hex_store"]), "w", encoding="utf-8").close()
        return False

    with open(get_abs_path(chroma_conf["md5_hex_store"]), "r", encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if line == md5_for_check:
                return True

    return False
```

**工作原理**:
- 维护MD5记录文件（`md5.text`）
- 每行存储一个已处理文件的MD5值
- 通过字符串匹配判断文件是否已处理

**优势**:
- 避免重复向量化，节省计算资源
- 支持增量更新，只处理新文件
- 简单高效，易于维护

##### 步骤3: 文档加载
```python
def get_file_documents(read_path: str):
    if read_path.endswith("txt"):
        return txt_loader(read_path)
    if read_path.endswith("pdf"):
        return pdf_loader(read_path)
    return []
```

**支持的格式**:
- `.txt`: 纯文本文件
- `.pdf`: PDF文档

##### 步骤4: 文档分块
```python
split_document: list[Document] = self.spliter.split_documents(documents)
```

**分块原理**:
- 按分隔符智能分割
- 控制块大小和重叠
- 生成多个Document块

##### 步骤5: 向量化存储
```python
self.vector_store.add_documents(split_document)
```

**存储过程**:
1. 调用嵌入模型生成向量
2. 存储到ChromaDB
3. 建立索引

##### 步骤6: MD5记录
```python
save_md5_hex(md5_hex)
```

**功能**: 将处理完成的文件MD5追加到记录文件

### MD5去重机制详解

#### 实现原理

```
┌─────────────────────────────────────────────────────────────┐
│                    MD5去重流程                                │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  1. 计算文件MD5                                               │
│     - 读取文件内容                                            │
│     - 计算MD5哈希值                                          │
│     - 生成16进制字符串                                        │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  2. 检查MD5记录文件                                           │
│     - 读取md5.text文件                                       │
│     - 逐行比对MD5值                                          │
│     - 判断是否已处理                                          │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  3. 处理决策                                                  │
│     ├─ 已处理: 跳过，记录日志                                │
│     └─ 未处理: 继续处理流程                                  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  4. 处理完成后记录MD5                                        │
│     - 追加到md5.text文件                                     │
│     - 标记为已处理                                          │
└─────────────────────────────────────────────────────────────┘
```

#### 代码实现

```python
# MD5计算
def get_file_md5_hex(filepath: str):
    md5_obj = hashlib.md5()
    chunk_size = 4096  # 4KB分块，避免大文件内存溢出

    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            md5_obj.update(chunk)

    return md5_obj.hexdigest()

# MD5检查
def check_md5_hex(md5_for_check: str):
    if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
        open(get_abs_path(chroma_conf["md5_hex_store"]), "w", encoding="utf-8").close()
        return False

    with open(get_abs_path(chroma_conf["md5_hex_store"]), "r", encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if line == md5_for_check:
                return True

    return False

# MD5保存
def save_md5_hex(md5_for_check: str):
    with open(get_abs_path(chroma_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
        f.write(md5_for_check + "\n")
```

### 使用示例

#### 初始化向量库
```python
from rag.vector_store import VectorStoreService

# 创建服务实例
vs = VectorStoreService()

# 加载所有文档到向量库
vs.load_document()
```

#### 向量检索
```python
# 获取检索器
retriever = vs.get_retriever()

# 执行检索
results = retriever.invoke("扫地机器人如何避障")

# 输出结果
for doc in results:
    print(f"内容: {doc.page_content}")
    print(f"元数据: {doc.metadata}")
    print("-" * 20)
```

#### 增量更新
```python
# 添加新文件到data/目录
# 重新调用load_document，只处理新文件
vs.load_document()
```

---

## RagSummarizeService详解

### 类概述

`RagSummarizeService`是RAG服务的核心实现类，负责将用户查询与向量检索到的参考资料结合，生成准确、专业的回答。

### 核心组件

#### 1. 初始化流程

```python
def __init__(self):
    # 1. 初始化向量存储服务
    self.vector_store = VectorStoreService()

    # 2. 获取向量检索器
    self.retriever = self.vector_store.get_retriever()

    # 3. 加载RAG专用提示词
    self.prompt_text = load_rag_prompts()

    # 4. 创建提示词模板
    self.prompt_template = PromptTemplate.from_template(self.prompt_text)

    # 5. 获取语言模型
    self.model = chat_model

    # 6. 初始化处理链
    self.chain = self._init_chain()
```

**初始化时序图**:
```
创建实例
    ↓
初始化向量存储服务
    ↓
获取检索器
    ↓
加载提示词模板
    ↓
获取语言模型
    ↓
构建处理链
    ↓
服务就绪
```

#### 2. 处理链构建

```python
def _init_chain(self):
    chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
    return chain
```

**链式处理流程**:
```
PromptTemplate → print_prompt → Model → StrOutputParser
     ↓              ↓              ↓           ↓
  格式化提示词    打印调试信息    模型推理    解析输出
```

**LCEL管道操作符**:
- 使用`|`操作符连接组件
- 从左到右依次执行
- 前一个组件的输出作为下一个组件的输入
- 支持流式处理和异步执行

### 核心方法

#### 1. retriever_docs() - 文档检索

```python
def retriever_docs(self, query: str) -> list[Document]:
    return self.retriever.invoke(query)
```

**功能**: 根据查询检索相关文档

**参数**:
- `query`: 用户查询字符串

**返回**:
- `list[Document]`: 相关文档列表

**使用示例**:
```python
docs = rag.retriever_docs("扫地机器人如何避障")
for doc in docs:
    print(f"内容: {doc.page_content}")
    print(f"元数据: {doc.metadata}")
```

#### 2. rag_summarize() - RAG总结生成

这是核心方法，实现了完整的RAG流程：

```python
def rag_summarize(self, query: str) -> str:
    # 步骤1: 向量检索
    context_docs = self.retriever_docs(query)

    # 步骤2: 上下文构建
    context = ""
    counter = 0
    for doc in context_docs:
        counter += 1
        context += f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

    # 步骤3-5: 调用处理链生成回答
    return self.chain.invoke(
        {
            "input": query,
            "context": context,
        }
    )
```

**详细流程**:

##### 步骤1: 向量检索
```python
context_docs = self.retriever_docs(query)
```

**检索过程**:
1. 将用户查询向量化
2. 在向量库中搜索相似文档
3. 返回Top-K相关文档

##### 步骤2: 上下文构建
```python
context = ""
counter = 0
for doc in context_docs:
    counter += 1
    context += f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"
```

**构建格式**:
```
【参考资料1】: 参考资料：扫地机器人采用激光雷达导航... | 参考元数据：{'source': 'data/扫地机器人100问.pdf', 'page': 15}
【参考资料2】: 参考资料：视觉导航通过摄像头识别环境... | 参考元数据：{'source': 'data/选购指南.txt', 'row': 42}
【参考资料3】: 参考资料：SLAM算法实现实时建图... | 参考元数据：{'source': 'data/故障排除.txt', 'line': 128}
【参考资料4】: 参考资料：多传感器融合提高导航精度... | 参考元数据：{'source': 'data/维护保养.txt', 'section': '导航系统'}
```

**设计优势**:
- 编号便于模型引用
- 包含元数据提供来源信息
- 结构化格式便于解析

##### 步骤3-5: 模型生成
```python
return self.chain.invoke(
    {
        "input": query,
        "context": context,
    }
)
```

**最终提示词示例**:
```
你是专注于"基于参考资料总结"的AI助手，需结合用户提问和向量检索到的参考资料，生成简洁准确的概括回答。

### 输入信息
1. 用户提问：小户型适合哪些扫地机器人
2. 参考资料：
【参考资料1】: 参考资料：小户型推荐使用体积小巧的扫地机器人，如圆形设计... | 参考元数据：{'source': 'data/选购指南.txt'}
【参考资料2】: 参考资料：对于60平米以下的小户型，建议选择吸力在2000Pa以上的机型... | 参考元数据：{'source': 'data/扫地机器人100问.pdf'}

### 严格遵守以下约束
1. 内容合规：禁止包含违法、侵权、攻击性信息
2. 事实准确：回答必须完全基于参考资料中的信息
3. 语言要求：仅用中文回答，语气客观、简洁
4. 聚焦提问：严格围绕用户原始提问总结
5. 格式要求：仅输出概括内容本身
```

### 完整工作流程

```
用户查询: "小户型适合哪些扫地机器人"
    ↓
┌─────────────────────────────────────────┐
│  1. 向量检索阶段                         │
│  - 查询向量化                            │
│  - 相似度搜索                            │
│  - 返回Top-4文档                         │
└─────────────────────────────────────────┘
    ↓
检索结果: [Document1, Document2, Document3, Document4]
    ↓
┌─────────────────────────────────────────┐
│  2. 上下文构建阶段                       │
│  - 格式化文档内容                        │
│  - 添加编号和元数据                      │
│  - 构建结构化上下文                      │
└─────────────────────────────────────────┘
    ↓
上下文字符串: "【参考资料1】: ... | 参考元数据：..."
    ↓
┌─────────────────────────────────────────┐
│  3. 提示词构建阶段                       │
│  - 加载RAG提示词模板                     │
│  - 填充用户查询                          │
│  - 填充参考上下文                        │
└─────────────────────────────────────────┘
    ↓
完整提示词: "你是专注于基于参考资料总结的AI助手..."
    ↓
┌─────────────────────────────────────────┐
│  4. 模型推理阶段                         │
│  - 调用语言模型                          │
│  - 基于上下文生成回答                    │
│  - 遵循约束条件                          │
└─────────────────────────────────────────┘
    ↓
模型输出: "对于小户型，建议选择体积小巧、吸力在2000Pa以上的扫地机器人..."
    ↓
┌─────────────────────────────────────────┐
│  5. 输出解析阶段                         │
│  - 解析为纯字符串                        │
│  - 返回最终结果                          │
└─────────────────────────────────────────┘
    ↓
最终回答: "对于小户型，建议选择体积小巧、吸力在2000Pa以上的扫地机器人..."
```

### 使用示例

#### 基本使用
```python
from rag.rag_service import RagSummarizeService

# 创建服务实例
rag = RagSummarizeService()

# 生成回答
answer = rag.rag_summarize("小户型适合哪些扫地机器人")
print(answer)
```

#### 单独检索文档
```python
# 只检索不生成
docs = rag.retriever_docs("扫地机器人故障")
for doc in docs:
    print(f"内容: {doc.page_content}")
    print(f"来源: {doc.metadata}")
```

#### 批量处理
```python
queries = [
    "小户型适合哪些扫地机器人",
    "扫地机器人如何避障",
    "扫地机器人维护保养"
]

for query in queries:
    answer = rag.rag_summarize(query)
    print(f"问题: {query}")
    print(f"回答: {answer}\n")
```

---

## 集成使用

### 在Agent中使用

```python
from agent.tools.agent_tools import rag_summarize

@tool(description="从向量存储中检索参考资料")
def rag_summarize(query: str) -> str:
    """
    从向量存储中检索参考资料并生成回答

    Args:
        query: 用户查询字符串

    Returns:
        str: 基于参考资料生成的回答
    """
    from rag.rag_service import RagSummarizeService
    rag = RagSummarizeService()
    return rag.rag_summarize(query)
```

### 在Web应用中使用

```python
import streamlit as st
from rag.rag_service import RagSummarizeService

# 创建服务实例
rag = RagSummarizeService()

# 用户界面
st.title("智能问答系统")
query = st.text_input("请输入问题")

if query:
    with st.spinner("正在思考..."):
        answer = rag.rag_summarize(query)
        st.write(answer)
```

### 在API服务中使用

```python
from fastapi import FastAPI
from rag.rag_service import RagSummarizeService

app = FastAPI()
rag = RagSummarizeService()

@app.post("/query")
async def query(query: str):
    answer = rag.rag_summarize(query)
    return {"answer": answer}
```

---

## 配置说明

### VectorStoreService配置

#### chroma.yml
```yaml
# 向量集合名称
collection_name: "robot_knowledge"

# 持久化目录
persist_directory: "chroma_db"

# 文档分块大小（字符数）
chunk_size: 500

# 分块重叠大小（字符数）
chunk_overlap: 50

# 分隔符优先级列表
separators: ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

# 检索返回的文档数量
k: 4

# 允许的文件类型
allow_knowledge_file_type: [".txt", ".pdf"]

# 数据文件目录
data_path: "data"

# MD5记录文件
md5_hex_store: "md5.text"
```

### RagSummarizeService配置

#### prompts/rag_summarize.txt
```python
你是专注于"基于参考资料总结"的AI助手，需结合用户提问和向量检索到的参考资料，生成简洁准确的概括回答。

### 输入信息
1. 用户提问：{input}
2. 参考资料：{context}

### 严格遵守以下约束
1. 内容合规：禁止包含违法、侵权、攻击性信息
2. 事实准确：回答必须完全基于参考资料中的信息
3. 语言要求：仅用中文回答，语气客观、简洁
4. 聚焦提问：严格围绕用户原始提问总结
5. 格式要求：仅输出概括内容本身
```

#### prompts.yml
```yaml
# RAG总结提示词路径
rag_summarize_prompt_path: "prompts/rag_summarize.txt"
```

### 参数调优建议

#### 向量检索参数

| 参数 | 小数据集 | 中数据集 | 大数据集 | 说明 |
|------|----------|----------|----------|------|
| `chunk_size` | 300-500 | 500-800 | 800-1200 | 根据文档长度调整 |
| `chunk_overlap` | 30-50 | 50-100 | 100-150 | 保持上下文连续性 |
| `k` | 3-5 | 4-8 | 6-10 | 检索文档数量 |

#### 提示词优化

1. **明确约束条件**
   - 事实准确性
   - 语言风格
   - 输出格式

2. **提供示例**
   - 正面示例
   - 负面示例

3. **控制输出长度**
   - 设置字数限制
   - 要求简洁回答

---

## 性能优化

### VectorStoreService优化

#### 1. 增量处理
```python
# MD5去重避免重复计算
if check_md5_hex(md5_hex):
    logger.info(f"文件已处理，跳过: {path}")
    continue
```

#### 2. 内存优化
```python
# 大文件分块处理
chunk_size = 4096  # 4KB
with open(filepath, "rb") as f:
    while chunk := f.read(chunk_size):
        md5_obj.update(chunk)
```

#### 3. 批量处理
```python
# 批量添加文档
self.vector_store.add_documents(split_document)
```

### RagSummarizeService优化

#### 1. 缓存机制
```python
from functools import lru_cache

@lru_cache(maxsize=100)
def rag_summarize(self, query: str) -> str:
    # 缓存常见查询
    ...
```

#### 2. 异步处理
```python
import asyncio

async def async_rag_summarize(self, query: str) -> str:
    context_docs = await self.async_retriever_docs(query)
    ...
```

#### 3. 流式输出
```python
def rag_summarize_stream(self, query: str):
    context_docs = self.retriever_docs(query)
    context = self._build_context(context_docs)

    for chunk in self.chain.stream({"input": query, "context": context}):
        yield chunk
```

### 系统级优化

#### 1. 向量库优化
- 使用SSD存储
- 增加内存缓存
- 优化索引结构

#### 2. 模型优化
- 使用量化模型
- 启用模型缓存
- 批量推理

#### 3. 网络优化
- 使用CDN加速
- 启用HTTP/2
- 连接池复用

---

## 最佳实践

### 文档管理

#### 1. 文档组织
```
data/
├── product/          # 产品文档
│   ├── manual.pdf
│   └── guide.txt
├── faq/             # 常见问题
│   └── questions.txt
└── technical/       # 技术文档
    └── specs.pdf
```

#### 2. 文档预处理
```python
def preprocess_document(text):
    # 清理HTML标签
    text = re.sub(r'<[^>]+>', '', text)

    # 统一换行符
    text = text.replace('\r\n', '\n')

    # 去除多余空格
    text = re.sub(r'\s+', ' ', text)

    return text.strip()
```

#### 3. 元数据管理
```python
documents = loader.load(path)
for doc in documents:
    doc.metadata.update({
        "source": path,
        "type": "manual",
        "category": "product",
        "date": datetime.now().isoformat(),
        "author": "technical_team"
    })
```

### 检索优化

#### 1. 查询优化
```python
def optimize_query(query):
    # 去除停用词
    query = remove_stopwords(query)

    # 同义词扩展
    query = expand_synonyms(query)

    # 纠正拼写
    query = spell_check(query)

    return query
```

#### 2. 混合检索
```python
def hybrid_search(query):
    # 关键词检索
    keyword_results = keyword_search(query)

    # 向量检索
    vector_results = vector_search(query)

    # 结果融合
    return merge_results(keyword_results, vector_results)
```

#### 3. 重排序
```python
def rerank_results(query, results):
    # 使用重排序模型
    reranked = reranker.rank(query, results)

    # 返回重排序后的结果
    return reranked[:k]
```

### 质量控制

#### 1. 回答质量评估
```python
def evaluate_answer(query, answer, context):
    # 相关性评分
    relevance = calculate_relevance(query, answer)

    # 准确性评分
    accuracy = verify_accuracy(answer, context)

    # 完整性评分
    completeness = check_completeness(query, answer)

    return {
        "relevance": relevance,
        "accuracy": accuracy,
        "completeness": completeness
    }
```

#### 2. 异常处理
```python
def rag_summarize_with_fallback(query):
    try:
        # 尝试RAG回答
        return rag.rag_summarize(query)
    except Exception as e:
        logger.error(f"RAG失败: {e}")
        # 降级到直接问答
        return direct_answer(query)
```

#### 3. 监控告警
```python
def monitor_rag_service():
    # 监控检索延迟
    latency = measure_retrieval_latency()

    # 监控回答质量
    quality = measure_answer_quality()

    # 监控系统资源
    resources = measure_system_resources()

    # 发送告警
    if latency > threshold or quality < threshold:
        send_alert(latency, quality, resources)
```

---

## 常见问题

### VectorStoreService相关

#### Q1: 向量库加载失败怎么办？

**A**: 检查以下几点：
1. 确认`data/`目录下有有效文件
2. 验证文件格式为支持的PDF或TXT
3. 检查文件编码是否为UTF-8
4. 确认ChromaDB服务正常运行

```python
# 诊断代码
import os
from utils.path_tool import get_abs_path

data_path = get_abs_path("data")
print(f"数据目录: {data_path}")
print(f"目录存在: {os.path.exists(data_path)}")

if os.path.exists(data_path):
    files = os.listdir(data_path)
    print(f"文件列表: {files}")
```

#### Q2: MD5去重不生效？

**A**: 检查MD5文件：
1. 确认`md5.text`文件存在
2. 检查文件权限
3. 验证MD5计算是否正确

```python
# 诊断代码
from utils.file_handler import get_file_md5_hex
from utils.path_tool import get_abs_path

file_path = "data/example.txt"
md5 = get_file_md5_hex(file_path)
print(f"文件MD5: {md5}")

md5_file = get_abs_path("md5.text")
with open(md5_file, "r") as f:
    content = f.read()
    print(f"MD5文件内容: {content}")
    print(f"MD5已记录: {md5 in content}")
```

#### Q3: 检索结果不准确？

**A**: 优化策略：
1. 调整`chunk_size`和`chunk_overlap`参数
2. 优化文档分块策略
3. 使用更高质量的嵌入模型
4. 增加检索数量`k`值

```python
# 优化配置
chunk_size: 800  # 增大分块
chunk_overlap: 100  # 增加重叠
k: 8  # 增加检索数量
```

### RagSummarizeService相关

#### Q4: 模型回答不准确？

**A**: 检查以下几点：
1. 验证检索到的文档是否相关
2. 检查提示词模板是否合理
3. 确认模型配置正确
4. 调整约束条件

```python
# 诊断代码
docs = rag.retriever_docs("测试查询")
print(f"检索到 {len(docs)} 个文档")
for i, doc in enumerate(docs):
    print(f"文档{i+1}: {doc.page_content[:100]}...")

# 检查提示词
from utils.prompt_loader import load_rag_prompts
prompt = load_rag_prompts()
print(f"提示词: {prompt}")
```

#### Q5: 回答速度慢？

**A**: 优化策略：
1. 启用缓存机制
2. 优化检索参数
3. 使用更快的模型
4. 实现异步处理

```python
# 启用缓存
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_rag_summarize(query):
    return rag.rag_summarize(query)
```

#### Q6: 如何处理无结果的情况？

**A**: 实现降级策略：
1. 检索结果为空时返回提示
2. 提供相关建议
3. 引导用户重新查询

```python
def rag_summarize_with_fallback(query):
    context_docs = rag.retriever_docs(query)

    if not context_docs:
        return "抱歉，没有找到相关资料。请尝试其他关键词或联系客服。"

    return rag.rag_summarize(query)
```

### 系统集成相关

#### Q7: 如何与Agent集成？

**A**: 按以下步骤集成：
1. 在`agent_tools.py`中定义工具
2. 使用`@tool`装饰器
3. 在`ReactAgent`中注册工具
4. 在提示词中说明工具用法

```python
from agent.tools.agent_tools import rag_summarize

@tool(description="从向量存储中检索参考资料")
def rag_summarize(query: str) -> str:
    from rag.rag_service import RagSummarizeService
    rag = RagSummarizeService()
    return rag.rag_summarize(query)
```

#### Q8: 如何监控RAG服务？

**A**: 实现监控指标：
1. 检索延迟
2. 回答质量
3. 系统资源
4. 错误率

```python
import time
import logging

logger = logging.getLogger(__name__)

def monitored_rag_summarize(query):
    start_time = time.time()

    try:
        answer = rag.rag_summarize(query)
        latency = time.time() - start_time

        logger.info(f"查询成功: {query}, 延迟: {latency:.2f}s")
        return answer

    except Exception as e:
        logger.error(f"查询失败: {query}, 错误: {e}")
        raise
```

---

## 扩展开发

### 支持更多文件格式

#### 添加Word文档支持
```python
def docx_loader(filepath: str) -> list[Document]:
    from docx import Document

    doc = Document(filepath)
    content = "\n".join([para.text for para in doc.paragraphs])

    return [Document(page_content=content, metadata={"source": filepath})]

def get_file_documents(read_path: str):
    if read_path.endswith("txt"):
        return txt_loader(read_path)
    if read_path.endswith("pdf"):
        return pdf_loader(read_path)
    if read_path.endswith("docx"):
        return docx_loader(read_path)  # 新增
    return []
```

#### 添加Markdown支持
```python
def markdown_loader(filepath: str) -> list[Document]:
    import markdown

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # 转换Markdown为HTML
    html = markdown.markdown(content)

    # 提取纯文本
    from bs4 import BeautifulSoup
    text = BeautifulSoup(html, "html.parser").get_text()

    return [Document(page_content=text, metadata={"source": filepath})]
```

### 添加重排序功能

```python
class RagSummarizeServiceWithRerank(RagSummarizeService):
    def __init__(self):
        super().__init__()
        self.reranker = load_reranker_model()

    def rerank_docs(self, query: str, docs: list[Document]) -> list[Document]:
        """使用重排序模型重新排序文档"""
        scores = self.reranker.rank(query, [doc.page_content for doc in docs])

        # 按分数排序
        ranked_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, score in ranked_docs]

    def rag_summarize(self, query: str) -> str:
        context_docs = self.retriever_docs(query)

        # 重排序
        reranked_docs = self.rerank_docs(query, context_docs)

        context = self._build_context(reranked_docs)
        return self.chain.invoke({"input": query, "context": context})
```

### 添加引用来源

```python
def rag_summarize_with_citations(self, query: str) -> dict:
    """生成带引用来源的回答"""
    context_docs = self.retriever_docs(query)
    context = self._build_context(context_docs)

    answer = self.chain.invoke({"input": query, "context": context})

    # 提取引用来源
    sources = []
    for doc in context_docs:
        source = {
            "content": doc.page_content[:100] + "...",
            "metadata": doc.metadata
        }
        sources.append(source)

    return {
        "answer": answer,
        "sources": sources
    }
```

### 添加置信度评分

```python
def rag_summarize_with_confidence(self, query: str) -> dict:
    """生成带置信度评分的回答"""
    context_docs = self.retriever_docs(query)

    # 计算置信度
    if not context_docs:
        confidence = 0.0
    elif len(context_docs) >= 4:
        confidence = 0.9
    elif len(context_docs) >= 2:
        confidence = 0.7
    else:
        confidence = 0.5

    answer = self.chain.invoke({
        "input": query,
        "context": self._build_context(context_docs)
    })

    return {
        "answer": answer,
        "confidence": confidence,
        "doc_count": len(context_docs)
    }
```

### 添加多语言支持

```python
class MultiLanguageRagService(RagSummarizeService):
    def __init__(self):
        super().__init__()
        self.language_detector = load_language_detector()

    def detect_language(self, text: str) -> str:
        """检测文本语言"""
        return self.language_detector.detect(text)

    def rag_summarize(self, query: str) -> str:
        # 检测查询语言
        language = self.detect_language(query)

        # 根据语言选择不同的提示词
        if language == "en":
            prompt_text = load_english_prompts()
        else:
            prompt_text = load_rag_prompts()

        # 使用对应的提示词
        original_prompt = self.prompt_template
        self.prompt_template = PromptTemplate.from_template(prompt_text)
        self.chain = self._init_chain()

        try:
            return super().rag_summarize(query)
        finally:
            # 恢复原始提示词
            self.prompt_template = original_prompt
            self.chain = self._init_chain()
```

### 添加实时更新

```python
class RealTimeRagService(RagSummarizeService):
    def __init__(self):
        super().__init__()
        self.file_watcher = FileWatcher()

    def watch_directory(self, directory: str):
        """监控目录变化"""
        self.file_watcher.watch(directory, self.on_file_change)

    def on_file_change(self, filepath: str):
        """文件变化时自动更新"""
        logger.info(f"检测到文件变化: {filepath}")

        # 重新加载文档
        self.vector_store.load_document()

        # 清除缓存
        self.clear_cache()

    def clear_cache(self):
        """清除缓存"""
        if hasattr(self, '_cache'):
            self._cache.clear()
```

---

## 总结

### 核心价值

VectorStoreService和RagSummarizeService构成了RAG系统的核心基础设施：

1. **VectorStoreService**: 提供高效的向量存储和检索能力
2. **RagSummarizeService**: 实现完整的检索增强生成流程

### 技术亮点

1. **智能去重**: MD5机制避免重复处理
2. **灵活分块**: 支持多种文档格式和分块策略
3. **高效检索**: 基于向量的语义搜索
4. **结构化上下文**: 便于模型理解和引用
5. **链式处理**: LCEL提供优雅的流程编排

### 应用场景

- 智能客服系统
- 知识库问答
- 文档检索
- 技术支持
- 教育培训

### 未来展望

1. **多模态支持**: 支持图像、音频等多模态检索
2. **实时更新**: 自动监控和更新知识库
3. **个性化**: 基于用户画像的个性化检索
4. **联邦学习**: 分布式知识库构建
5. **边缘计算**: 本地化部署和推理

---

## 附录

### A. 配置文件完整示例

#### chroma.yml
```yaml
# 向量集合名称
collection_name: "robot_knowledge"

# 持久化目录
persist_directory: "chroma_db"

# 文档分块配置
chunk_size: 500
chunk_overlap: 50
separators: ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

# 检索配置
k: 4

# 文件配置
allow_knowledge_file_type: [".txt", ".pdf"]
data_path: "data"
md5_hex_store: "md5.text"
```

#### prompts.yml
```yaml
# 提示词路径配置
main_prompt_path: "prompts/main_prompt.txt"
report_prompt_path: "prompts/report_prompt.txt"
rag_summarize_prompt_path: "prompts/rag_summarize.txt"
```

### B. 代码示例

#### 完整使用示例
```python
from rag.vector_store import VectorStoreService
from rag.rag_service import RagSummarizeService

# 初始化向量库
vs = VectorStoreService()
vs.load_document()

# 创建RAG服务
rag = RagSummarizeService()

# 执行查询
query = "小户型适合哪些扫地机器人"
answer = rag.rag_summarize(query)

print(f"问题: {query}")
print(f"回答: {answer}")
```

#### 性能监控示例
```python
import time
from rag.rag_service import RagSummarizeService

rag = RagSummarizeService()

queries = [
    "小户型适合哪些扫地机器人",
    "扫地机器人如何避障",
    "扫地机器人维护保养"
]

for query in queries:
    start_time = time.time()
    answer = rag.rag_summarize(query)
    latency = time.time() - start_time

    print(f"查询: {query}")
    print(f"回答: {answer}")
    print(f"延迟: {latency:.2f}s")
    print("-" * 50)
```

### C. 参考资料

- [LangChain文档](https://python.langchain.com/)
- [ChromaDB文档](https://docs.trychroma.com/)
- [RAG论文](https://arxiv.org/abs/2005.11401)
- [向量检索最佳实践](https://www.pinecone.io/learn/)

---

**文档版本**: v1.0
**最后更新**: 2026-04-13
**维护者**: 智扫通技术团队