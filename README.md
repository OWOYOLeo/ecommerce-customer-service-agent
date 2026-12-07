# Commerce Support Agent

面向电商客服场景的多 Agent 应用，包含意图识别、专家路由、RAG 知识检索、分层会话记忆，以及可重复运行的评测。

## 功能

- 识别退款、发票、支付、登录、物流、转人工等 19 类意图，结合 LLM、Embedding 和规则匹配。
- 按领域路由到客服 Agent，支持复合问题并行处理、健康度降级和转人工。
- 基于 ChromaDB 实现多查询召回、去重和重排，业务类问题首轮先检索知识库。
- 使用 Redis 管理会话与账号，ChromaDB 保存摘要和用户画像。
- 提供 JWT 鉴权、管理员权限、用户数据隔离、敏感信息脱敏、限流及 LLM 并发控制。
- 提供意图、检索、RAG 回答及多轮模拟评测，附自建评测数据和单元测试。

## 技术栈

Python · FastAPI · asyncio · Anthropic-compatible API · Redis · ChromaDB · Docker Compose

## 启动

需要 Docker、Docker Compose 以及支持 Anthropic Messages 协议的模型服务。

```bash
cp .env.example .env
```

在 `.env` 中设置模型服务和账号配置：

```dotenv
ANTHROPIC_API_KEY=your_api_key
ANTHROPIC_MODEL=your_model_name
ANTHROPIC_BASE_URL=https://api.anthropic.com
COMMERCEAGENT_JWT_SECRET=replace_with_a_random_long_string
COMMERCEAGENT_ADMIN_USERNAME=admin
COMMERCEAGENT_ADMIN_PASSWORD=replace_with_a_strong_password
```

JWT 密钥可通过 `python -c "import secrets; print(secrets.token_urlsafe(32))"` 生成。
Redis 密码应自行设置，保持 `.env` 中 `REDIS_PASSWORD` 和 `REDIS_URL` 的配置一致。

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f commerceagent
```

镜像首次构建会下载 embedding 模型，需要访问模型托管服务。
API 文档位于 http://localhost:8000/docs，健康检查位于 http://localhost:8000/health。
在 Swagger 中登录并使用返回的 token 授权后，可调用聊天与知识库接口。
新部署需要导入知识库内容。`evaluation/datasets/kb_corpus.json` 是评测语料，具体字段和导入接口以 API 文档为准。

## 主要接口

| 接口 | 用途 |
| --- | --- |
| `POST /auth/register` | 注册账号 |
| `POST /auth/login` | 登录并获取 token |
| `POST /chat` | 多轮客服对话 |
| `POST /search` | 检索知识库 |
| `POST /knowledge/add` | 管理员添加知识 |
| `POST /knowledge/upload` | 管理员上传知识文件 |
| `GET /monitor` | 管理员查看运行状态 |

## 测试与评测

Python 本地开发环境建议使用 3.12。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest tests -q -p no:cacheprovider
```

测试使用假对象与内存 Redis，覆盖鉴权、限流、编排、记忆、检索和评测逻辑。
需要调用真实模型的离线评测应另行配置 API，运行前查看各模块帮助：

```bash
python -m evaluation.intent_eval --help
python -m evaluation.retrieval_eval --help
python -m evaluation.rag_answer_eval --help
python -m evaluation.simulation --help
```

多轮模拟场景位于 `evaluation/scenarios/`，负载测试入口为 `scripts/loadtest.py`。模型评测和负载测试可能产生 API 费用。

## 目录

```text
agents/       Agent 编排与业务工具
api/          FastAPI 接口
core/         意图、鉴权、限流、脱敏及 LLM 并发控制
mcp/          检索与工具管理
memory/       分层会话记忆
monitor/      运行监控
skills/       运行时加载的客服 Skill
evaluation/   自建数据与评测代码
tests/        单元测试
config/       Nginx 和 Prometheus 配置
```

## 项目范围

本仓库提供客服 Agent 后端与 API，可通过 Swagger 调试；业务订单、退款等工具的真实系统接入范围以 `agents/tools.py` 为准。自建数据上的评测结果需要结合数据切分、模型配置和运行条件解读。
