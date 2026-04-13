"""
RAG检索增强生成服务模块

本模块实现了基于向量检索的问答服务，通过以下流程为用户提供准确、专业的回答：
1. 向量检索：根据用户查询在向量库中搜索相关文档
2. 上下文构建：将检索到的文档格式化为结构化上下文
3. 提示词生成：结合用户查询和参考上下文构建完整提示词
4. 模型推理：调用语言模型基于上下文生成回答
5. 结果解析：将模型输出解析为纯文本字符串

核心特性：
- 支持语义检索，理解用户真实意图
- 基于真实资料生成回答，确保准确性
- 结构化上下文构建，便于模型理解
- 链式处理流程，高效可靠
"""
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model


def print_prompt(prompt):
    """
    调试辅助函数：打印提示词内容

    功能：
    - 打印格式化的提示词内容
    - 用于开发调试时查看最终传递给模型的提示词
    - 验证变量填充和上下文构建是否正确

    Args:
        prompt: PromptTemplate对象，包含格式化后的提示词内容

    Returns:
        PromptTemplate: 原样返回提示词对象，支持链式调用
    """
    print("="*20)
    print(prompt.to_string())
    print("="*20)
    return prompt


class RagSummarizeService(object):
    """
    RAG检索增强生成服务类

    核心职责：
    - 管理向量存储和检索器
    - 构建RAG处理链
    - 实现检索增强生成流程
    - 生成基于上下文的准确回答

    工作流程：
    用户查询 → 向量检索 → 上下文构建 → 提示词生成 → 模型推理 → 结果返回
    """

    def __init__(self):
        """
        初始化RAG服务实例

        初始化步骤：
        1. 创建向量存储服务实例
        2. 获取向量检索器
        3. 加载RAG专用提示词模板
        4. 创建提示词模板对象
        5. 获取语言模型实例
        6. 构建处理链

        组件说明：
        - vector_store: 向量数据库服务，负责文档存储和检索
        - retriever: 向量检索器，执行语义搜索
        - prompt_template: 提示词模板，定义模型行为规范
        - model: 语言模型，执行推理生成
        - chain: 处理链，串联整个RAG流程
        """
        # 初始化向量存储服务，管理ChromaDB向量数据库
        self.vector_store = VectorStoreService()

        # 获取向量检索器，用于语义相似度搜索
        self.retriever = self.vector_store.get_retriever()

        # 加载RAG专用提示词模板，定义模型回答规范
        self.prompt_text = load_rag_prompts()

        # 创建提示词模板对象，支持变量填充
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)

        # 获取语言模型实例，用于生成回答
        self.model = chat_model

        # 构建处理链，串联提示词、模型和输出解析
        self.chain = self._init_chain()

    def _init_chain(self):
        """
        初始化RAG处理链

        链式处理流程：
        PromptTemplate → print_prompt → Model → StrOutputParser
             ↓              ↓              ↓           ↓
        格式化提示词    打印调试信息    模型推理    解析输出

        使用LCEL（LangChain Expression Language）管道操作符构建处理链：
        - 每个组件的输出作为下一个组件的输入
        - 支持流式处理和异步执行
        - 便于调试和监控

        Returns:
            Chain: 构建好的处理链对象
        """
        # 使用管道操作符|构建处理链
        chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
        return chain

    def retriever_docs(self, query: str) -> list[Document]:
        """
        根据查询检索相关文档

        功能：
        - 将用户查询向量化
        - 在向量库中执行语义相似度搜索
        - 返回最相关的Top-K文档

        Args:
            query: 用户查询字符串，如"小户型适合哪些扫地机器人"

        Returns:
            list[Document]: 相关文档列表，每个文档包含内容和元数据
                           Document.page_content: 文档内容
                           Document.metadata: 文档元数据（来源、页码等）

        Example:
            >>> docs = rag.retriever_docs("扫地机器人如何避障")
            >>> for doc in docs:
            ...     print(f"内容: {doc.page_content}")
            ...     print(f"来源: {doc.metadata}")
        """
        return self.retriever.invoke(query)

    def rag_summarize(self, query: str) -> str:
        """
        执行RAG检索增强生成，生成基于上下文的回答

        完整流程：
        1. 向量检索：根据查询在向量库中搜索相关文档
        2. 上下文构建：将检索到的文档格式化为结构化上下文
        3. 提示词生成：结合用户查询和参考上下文构建完整提示词
        4. 模型推理：调用语言模型基于上下文生成回答
        5. 结果解析：将模型输出解析为纯文本字符串

        Args:
            query: 用户查询字符串，如"小户型适合哪些扫地机器人"

        Returns:
            str: 基于参考资料生成的准确回答，纯文本格式

        Example:
            >>> answer = rag.rag_summarize("小户型适合哪些扫地机器人")
            >>> print(answer)
            "对于小户型，建议选择体积小巧、吸力在2000Pa以上的扫地机器人..."

        处理细节：
        - 检索Top-K相关文档（K值在配置文件中设置）
        - 为每个文档添加编号和元数据信息
        - 构建结构化的参考上下文
        - 传递给处理链生成最终回答
        """
        # 步骤1: 向量检索，获取相关文档
        context_docs = self.retriever_docs(query)

        # 步骤2: 构建结构化上下文字符串
        context = ""
        counter = 0
        for doc in context_docs:
            counter += 1
            # 格式化每个文档，添加编号和元数据
            context += f"【参考资料{counter}】: 参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

        # 步骤3-5: 调用处理链生成回答
        # 传递用户查询和参考上下文给处理链
        return self.chain.invoke(
            {
                "input": query,      # 用户原始查询
                "context": context,  # 检索到的参考上下文
            }
        )


if __name__ == '__main__':
    # 创建RAG服务实例
    rag = RagSummarizeService()

    # 测试RAG服务，生成回答
    print(rag.rag_summarize("小户型适合哪些扫地机器人"))
