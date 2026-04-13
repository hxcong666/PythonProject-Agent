from typing import Callable
from utils.prompt_loader import load_system_prompts, load_report_prompts
from langchain.agents import AgentState
from langchain.agents.middleware import wrap_tool_call, before_model, dynamic_prompt, ModelRequest
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command
from utils.logger_handler import logger


@wrap_tool_call
def monitor_tool(
        request: ToolCallRequest,  # 工具调用请求对象，包含工具名称和参数
        handler: Callable[[ToolCallRequest], ToolMessage | Command],  # 工具执行函数本身
) -> ToolMessage | Command:  # 返回工具执行结果或命令
    """
    工具调用监控中间件

    功能：
    - 记录工具调用的名称和参数
    - 监控工具执行结果
    - 特殊处理报告生成场景的上下文标记
    - 捕获和记录工具调用异常

    Args:
        request: 工具调用请求，包含工具名称和参数信息
        handler: 实际执行工具调用的处理函数

    Returns:
        工具执行的结果消息或命令对象
    """
    # 记录工具调用信息
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    try:
        # 执行工具调用
        result = handler(request)
        logger.info(f"[tool monitor]工具{request.tool_call['name']}调用成功")

        # 特殊处理：如果是报告生成上下文注入工具，设置报告生成标记
        if request.tool_call['name'] == "fill_context_for_report":
            request.runtime.context["report"] = True

        return result
    except Exception as e:
        # 捕获并记录工具调用异常
        logger.error(f"工具{request.tool_call['name']}调用失败，原因：{str(e)}")
        raise e


@before_model
def log_before_model(
        state: AgentState,  # Agent状态对象，包含消息历史等信息
        runtime: Runtime,  # 运行时对象，记录执行过程中的上下文信息
):
    """
    模型调用前日志记录中间件

    功能：
    - 在LLM模型调用前记录状态信息
    - 记录消息数量和最后一条消息的内容
    - 用于调试和监控Agent执行过程

    Args:
        state: Agent的当前状态，包含消息历史
        runtime: 运行时上下文，包含执行过程中的信息

    Returns:
        None，不修改状态，仅用于日志记录
    """
    # 记录即将调用模型时的消息数量
    logger.info(f"[log_before_model]即将调用模型，带有{len(state['messages'])}条消息。")

    # 记录最后一条消息的类型和内容（debug级别）
    logger.debug(f"[log_before_model]{type(state['messages'][-1]).__name__} | {state['messages'][-1].content.strip()}")

    return None


@dynamic_prompt  # 装饰器：每次生成提示词前调用此函数
def report_prompt_switch(request: ModelRequest):  # 模型请求对象，包含运行时上下文
    """
    动态提示词切换中间件

    功能：
    - 根据运行时上下文动态选择系统提示词
    - 支持报告生成场景和普通场景的提示词切换
    - 实现场景化的Agent行为适配

    Args:
        request: 模型请求对象，包含运行时上下文信息

    Returns:
        str: 适合当前场景的系统提示词内容
    """
    # 从运行时上下文中获取报告生成标记，默认为False
    is_report = request.runtime.context.get("report", False)

    # 根据场景选择相应的提示词
    if is_report:  # 报告生成场景，返回报告生成专用提示词
        return load_report_prompts()

    # 普通场景，返回标准系统提示词
    return load_system_prompts()
