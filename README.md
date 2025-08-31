# LLM-Milvus RAG 项目

基于大语言模型和检索增强生成的智能问答系统，支持文档爬虫和双路召回技术。

## 技术栈

- **LLM**: Kimi (月之暗面)
- **Embedding**: SiliconFlow API (BAAI/bge-large-zh-v1.5)
- **向量数据库**: Milvus 2.4+ (稠密 + 稀疏向量双路召回)
- **Web框架**: FastAPI + Streamlit
- **爬虫**: NSFC网站数据抓取

## 项目结构

```
llm-milvus_爬虫/
├── Makefile                   # 项目命令管理
├── src/                       # 源代码
│   ├── api/                   # FastAPI服务
│   ├── cli/                   # 命令行工具
│   ├── document_loader/       # 文档处理
│   ├── embedding/             # 向量嵌入
│   ├── vector_store/          # Milvus存储
│   ├── retrieval/             # 检索模块
│   ├── generation/            # LLM生成
│   ├── scrapers/              # 网页爬虫
│   └── web/                   # Streamlit界面
├── config/                    # 配置文件
├── docker/                    # Milvus容器
├── data/                      # 数据存储
└── tests/                     # 测试用例
```

## 快速开始

```bash
# 1. 初始化开发环境 (一键安装依赖 + 启动Milvus)
make init-env

# 2. 配置API密钥 (编辑.env文件)
vim .env

# 3. 启动服务
make run-web      # Streamlit界面: http://localhost:8501
make run-api      # FastAPI服务: http://localhost:8000
```

## 核心功能

### RAG问答系统
```bash
# Web界面
make run-web

# API服务
make run-api

# 命令行
python -m src.cli.cli query "问题内容"
```

### NSFC数据爬虫
```bash
# 测试爬虫连接
make scrape-test

# 爬取测试数据 (3页)
make scrape-nsfc

# 运行演示
make scrape-demo
```

### 文档处理
```bash
# 上传文档
python -m src.cli.cli upload data/sample_docs/

# 处理爬虫数据
python -m src.cli.cli upload data/nsfc_test/
```

## 开发命令

```bash
make help         # 查看所有命令
make dev-install  # 安装开发依赖
make test         # 运行测试
make format       # 代码格式化
make lint         # 代码检查
make clean        # 清理缓存
```

## Docker服务

```bash
make docker-up    # 启动Milvus (包含Attu管理界面)
make docker-down  # 停止服务
make docker-logs  # 查看日志
```

管理界面: http://localhost:3000