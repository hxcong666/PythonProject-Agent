from langchain.agents import create_agent
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts
from agent.tools.agent_tools import (rag_summarize, get_weather, get_user_location, get_user_id,
                                     get_current_month, fetch_external_data, fill_context_for_report)
from agent.tools.middleware import monitor_tool, log_before_model, report_prompt_switch


class ReactAgent:
    """基于LangChain的ReAct模式Agent实现类"""

    def __init__(self):
        """初始化ReactAgent实例，配置模型、工具和中间件"""
        self.agent = create_agent(
            model=chat_model,  # 聊天模型实例
            system_prompt=load_system_prompts(),  # 系统提示词，定义Agent行为规范
            tools=[  # Agent可调用的工具列表
                rag_summarize,  # 向量检索工具
                get_weather,  # 天气查询工具
                get_user_location,  # 用户位置获取工具
                get_user_id,  # 用户ID获取工具
                get_current_month,  # 当前月份获取工具
                fetch_external_data,  # 外部数据获取工具
                fill_context_for_report  # 报告上下文注入工具
            ],
            middleware=[  # 中间件列表，用于监控和处理Agent执行过程
                monitor_tool,  # 工具调用监控中间件
                log_before_model,  # 模型调用前日志记录中间件
                report_prompt_switch  # 动态提示词切换中间件
            ],
        )

    def execute_stream(self, query: str):
        """
        流式执行Agent查询并生成响应

        Args:
            query: 用户查询字符串

        Yields:
            str: Agent生成的响应内容片段
        """
        # 构造输入消息字典，符合LangChain的消息格式
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }

        # 流式执行Agent，context参数用于控制提示词切换逻辑
        # stream_mode="values"返回完整状态值，context={"report": False}初始化上下文标记
        for chunk in self.agent.stream(input_dict, stream_mode="values", context={"report": False}):
            # 提取最新消息
            latest_message = chunk["messages"][-1]
            # 过滤空内容并生成响应片段
            if latest_message.content:
                yield latest_message.content.strip() + "\n"


if __name__ == '__main__':
    # 创建ReactAgent实例
    agent = ReactAgent()

    # 流式执行查询并打印结果
    for chunk in agent.execute_stream("给我生成我的使用报告"):
        print(chunk, end="", flush=True)
