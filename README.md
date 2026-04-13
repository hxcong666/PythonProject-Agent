# 智扫通机器人智能客服系统

基于LangChain和ReAct模式的扫地机器人智能客服系统，集成RAG检索增强生成、工具调用、动态提示词切换等先进AI技术。

## 项目简介

智扫通是一个专业的扫地机器人智能客服系统，能够为用户提供：
- 专业的扫地机器人使用咨询
- 智能故障诊断与排除
- 个性化使用报告生成
- 实时天气环境适配建议
- 基于知识库的专业问答

## 核心特性

### 🤖 ReAct智能Agent
- 采用"思考-行动-观察"循环模式
- 自主工具调用与决策
- 多轮对话与上下文理解

### 📚 RAG检索增强生成
- 基于ChromaDB的向量知识库
- 支持PDF、TXT等多种文档格式
- 智能文档分块与语义检索
- MD5去重避免重复加载

### 🛠️ 丰富的工具生态
- **rag_summarize**: 向量库专业资料检索
- **get_weather**: 城市天气环境查询
- **get_user_location**: 用户位置获取
- **get_user_id**: 用户身份识别
- **get_current_month**: 时间信息获取
- **fetch_external_data**: 外部数据查询
- **fill_context_for_report**: 报告生成上下文注入

### 🔄 动态提示词切换
- 场景化提示词适配
- 报告生成专用提示词
- 普通咨询标准提示词
- 中间件自动上下文管理

### 📊 个性化报告生成
- 用户使用记录分析
- 清洁效率评估
- 耗材状态监控
- 使用对比分析
- 保养建议生成

## 技术架构

### 系统架构图
```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit前端界面                        │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    ReactAgent核心层                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  工具调用层   │  │  中间件层     │  │  提示词层     │      │
│  │ agent_tools  │  │  middleware   │  │  prompts     │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      服务支撑层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  RAG服务     │  │  向量存储     │  │  模型工厂     │      │
│  │ rag_service  │  │vector_store  │  │ model.factory│      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      基础设施层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ ChromaDB     │  │ 阿里云模型    │  │  配置管理     │      │
│  │ 向量数据库    │  │ Qwen/Embed   │  │  config/     │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

### 技术栈
- **前端框架**: Streamlit
- **AI框架**: LangChain
- **向量数据库**: ChromaDB
- **大语言模型**: 阿里云Qwen系列
- **嵌入模型**: 阿里云text-embedding-v4
- **配置管理**: YAML
- **日志系统**: Python logging

## 项目结构

```
PythonProject-Agent/
├── agent/                      # Agent核心模块
│   ├── react_agent.py          # ReAct Agent实现
│   ├── tools/                  # 工具集合
│   │   ├── agent_tools.py      # 工具函数定义
│   │   └── middleware.py       # 中间件处理
│   └── chroma_db/              # Agent专用向量库
├── rag/                        # RAG检索模块
│   ├── rag_service.py          # RAG服务实现
│   ├── vector_store.py         # 向量存储管理
│   └── chroma_db/              # RAG向量库
├── model/                      # 模型管理模块
│   └── factory.py              # 模型工厂
├── utils/                      # 工具模块
│   ├── config_handler.py      # 配置加载
│   ├── logger_handler.py      # 日志处理
│   ├── file_handler.py        # 文件处理
│   ├── path_tool.py           # 路径工具
│   └── prompt_loader.py       # 提示词加载
├── config/                     # 配置文件
│   ├── agent.yml              # Agent配置
│   ├── chroma.yml             # 向量库配置
│   ├── prompts.yml            # 提示词配置
│   └── rag.yml                # RAG配置
├── prompts/                    # 提示词模板
│   ├── main_prompt.txt        # 主提示词
│   ├── report_prompt.txt      # 报告生成提示词
│   └── rag_summarize.txt      # RAG总结提示词
├── data/                       # 数据文件
│   ├── external/              # 外部数据
│   │   └── records.csv        # 用户使用记录
│   ├── 扫地机器人100问.pdf
│   ├── 扫拖一体机器人100问.txt
│   ├── 故障排除.txt
│   ├── 维护保养.txt
│   └── 选购指南.txt
├── logs/                       # 日志文件
├── app.py                      # Streamlit应用入口
└── README.md                   # 项目文档
```

## 核心模块说明

### 1. ReactAgent (`agent/react_agent.py`)
基于LangChain的ReAct模式Agent实现，负责：
- 工具调用管理
- 中间件集成
- 流式响应生成
- 上下文状态管理

### 2. 工具系统 (`agent/tools/`)
#### agent_tools.py
提供7个核心工具：
- **rag_summarize**: 向量库检索
- **get_weather**: 天气查询
- **get_user_location**: 位置获取
- **get_user_id**: 用户ID获取
- **get_current_month**: 月份获取
- **fetch_external_data**: 外部数据查询
- **fill_context_for_report**: 报告上下文注入

#### middleware.py
三个关键中间件：
- **monitor_tool**: 工具调用监控
- **log_before_model**: 模型调用前日志
- **report_prompt_switch**: 动态提示词切换

### 3. RAG服务 (`rag/`)
#### rag_service.py
RAG检索增强生成服务：
- 向量检索
- 上下文构建
- 模型总结生成

#### vector_store.py
向量存储管理：
- 文档加载与分块
- 向量化存储
- MD5去重机制
- 检索器提供

### 4. 模型工厂 (`model/factory.py`)
统一模型管理：
- 聊天模型创建
- 嵌入模型创建
- 模型配置管理

### 5. 工具模块 (`utils/`)
- **config_handler.py**: YAML配置加载
- **logger_handler.py**: 日志系统配置
- **file_handler.py**: 文件处理工具
- **path_tool.py**: 路径管理工具
- **prompt_loader.py**: 提示词加载

## 安装部署

### 环境要求
- Python 3.8+
- pip包管理器

### 安装步骤

1. **克隆项目**
```bash
git clone <repository-url>
cd PythonProject-Agent
```

2. **创建虚拟环境**
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows
```

3. **安装依赖**
```bash
pip install -r requirements.txt
```

4. **配置环境变量**
创建`.env`文件并配置：
```env
# 阿里云API配置
DASHSCOPE_API_KEY=your_api_key_here

# 其他配置项根据需要添加
```

5. **配置系统参数**
编辑`config/`目录下的配置文件：
- `agent.yml`: Agent相关配置
- `chroma.yml`: 向量库配置
- `prompts.yml`: 提示词路径配置
- `rag.yml`: RAG模型配置

6. **初始化向量库**
```bash
python -c "from rag.vector_store import VectorStoreService; VectorStoreService().load_document()"
```

7. **启动应用**
```bash
streamlit run app.py
```

## 使用指南

### 基本使用

1. **启动系统**
```bash
streamlit run app.py
```

2. **访问界面**
浏览器打开 `http://localhost:8501`

3. **交互方式**
- 在输入框中输入问题
- 系统会自动思考并调用相应工具
- 获得专业的回答和建议

### 功能示例

#### 1. 普通咨询
```
用户: 小户型适合哪些扫地机器人？
系统: [调用rag_summarize检索相关资料]
      [生成专业建议]
```

#### 2. 天气适配
```
用户: 我在深圳，今天天气适合用扫地机器人吗？
系统: [调用get_user_location获取位置]
      [调用get_weather查询天气]
      [给出使用建议]
```

#### 3. 报告生成
```
用户: 生成我的使用报告
系统: [调用get_user_id获取用户ID]
      [调用get_current_month获取月份]
      [调用fill_context_for_report注入上下文]
      [调用fetch_external_data获取使用记录]
      [生成个性化报告]
```

#### 4. 故障诊断
```
用户: 我的扫地机器人不工作了怎么办？
系统: [调用rag_summarize检索故障排除资料]
      [提供诊断步骤和解决方案]
```

### 高级功能

#### 自定义知识库
将专业文档放入`data/`目录：
- 支持PDF格式
- 支持TXT格式
- 自动分块和向量化
- MD5去重避免重复

#### 提示词定制
编辑`prompts/`目录下的提示词文件：
- `main_prompt.txt`: 主系统提示词
- `report_prompt.txt`: 报告生成提示词
- `rag_summarize.txt`: RAG总结提示词

#### 工具扩展
在`agent/tools/agent_tools.py`中添加新工具：
```python
@tool(description="工具描述")
def new_tool(param: str) -> str:
    # 工具实现逻辑
    return result
```

## 配置说明

### agent.yml
```yaml
external_data_path: data/external/records.csv
```

### chroma.yml
```yaml
collection_name: "robot_knowledge"
persist_directory: "chroma_db"
chunk_size: 500
chunk_overlap: 50
separators: ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
k: 4
allow_knowledge_file_type: [".txt", ".pdf"]
data_path: "data"
md5_hex_store: "md5.text"
```

### prompts.yml
```yaml
main_prompt_path: "prompts/main_prompt.txt"
report_prompt_path: "prompts/report_prompt.txt"
rag_summarize_prompt_path: "prompts/rag_summarize.txt"
```

### rag.yml
```yaml
chat_model_name: "qwen3-max"
embedding_model_name: "text-embedding-v4"
```

## 开发指南

### 代码规范
- 遵循PEP 8代码风格
- 使用类型注解
- 添加详细的文档字符串
- 编写单元测试

### 调试技巧
1. **查看日志**
```bash
tail -f logs/agent_*.log
```

2. **测试工具**
```bash
python agent/tools/agent_tools.py
```

3. **测试RAG**
```bash
python rag/rag_service.py
```

4. **测试向量库**
```bash
python rag/vector_store.py
```

### 扩展开发

#### 添加新工具
1. 在`agent_tools.py`中定义工具函数
2. 使用`@tool`装饰器
3. 在`ReactAgent`中注册工具
4. 在提示词中说明工具用法

#### 添加新中间件
1. 在`middleware.py`中定义中间件函数
2. 使用相应的装饰器（`@wrap_tool_call`、`@before_model`、`@dynamic_prompt`）
3. 在`ReactAgent`中注册中间件

#### 自定义提示词
1. 编辑对应的提示词文件
2. 更新`prompts.yml`配置
3. 重启应用生效

## 常见问题

### Q1: 向量库加载失败？
**A**: 检查`data/`目录下是否有有效文件，确认文件格式为支持的PDF或TXT。

### Q2: 模型调用报错？
**A**: 检查`.env`文件中的API密钥配置，确认网络连接正常。

### Q3: 报告生成不准确？
**A**: 检查`data/external/records.csv`数据格式，确认用户ID和月份格式正确。

### Q4: 流式响应卡顿？
**A**: 调整`app.py`中的`time.sleep(0.01)`参数，优化网络连接。

## 性能优化

### 向量检索优化
- 调整`chunk_size`和`chunk_overlap`参数
- 优化检索数量`k`值
- 使用更高效的嵌入模型

### 响应速度优化
- 启用模型响应缓存
- 优化工具调用逻辑
- 减少不必要的中间件

### 内存优化
- 控制向量库大小
- 定期清理日志文件
- 优化文档分块策略

## 安全建议

1. **API密钥管理**
   - 使用环境变量存储敏感信息
   - 定期更换API密钥
   - 不要将密钥提交到版本控制

2. **数据安全**
   - 对外部数据进行验证
   - 限制文件上传大小
   - 定期备份数据库

3. **访问控制**
   - 添加用户认证
   - 限制API调用频率
   - 监控异常访问

## 贡献指南

欢迎贡献代码、报告问题或提出改进建议！

1. Fork项目
2. 创建特性分支
3. 提交更改
4. 推送到分支
5. 创建Pull Request

## 许可证

本项目采用MIT许可证。

## 联系方式

- 项目地址: [GitHub Repository]
- 问题反馈: [Issues]
- 技术支持: [Support Email]

## 更新日志

### v1.0.0 (2026-04-13)
- 初始版本发布
- 实现ReAct Agent核心功能
- 集成RAG检索增强生成
- 支持报告生成功能
- 完善工具调用系统
- 添加中间件支持

## 致谢

感谢以下开源项目的支持：
- LangChain
- Streamlit
- ChromaDB
- 阿里云DashScope

---

**智扫通 - 让扫地机器人更智能** 🤖🧹