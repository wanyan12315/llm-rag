# LLM RAG Project Makefile

.PHONY: help install dev-install test lint format type-check clean run-api run-web run-cli docker-up docker-down

# 检测操作系统
ifeq ($(OS),Windows_NT)
    # Windows 系统
    DETECTED_OS := Windows
    PYTHON := python
    RM := del /q /s
    RMDIR := rmdir /s /q
    MKDIR := mkdir
    SLEEP := timeout /t
    FIND := powershell -Command "Get-ChildItem -Path . -Include"
    DOCKER_COMPOSE := docker-compose
else
    # Linux/Mac 系统
    DETECTED_OS := $(shell uname -s)
    PYTHON := python3
    RM := rm -f
    RMDIR := rm -rf
    MKDIR := mkdir -p
    SLEEP := sleep
    FIND := find . -name
    DOCKER_COMPOSE := docker-compose
endif

# 默认目标
help:
	@echo "LLM RAG Project - 可用命令："
	@echo ""
	@echo "📦 安装和环境:"
	@echo "  install       - 安装生产依赖"
	@echo "  dev-install   - 安装开发依赖"
	@echo "  clean         - 清理缓存和临时文件"
	@echo ""
	@echo "🧪 测试和质量:"
	@echo "  test          - 运行所有测试"
	@echo "  test-unit     - 运行单元测试"
	@echo "  test-api      - 运行API测试"
	@echo "  test-cov      - 运行测试并生成覆盖率报告"
	@echo "  lint          - 代码风格检查"
	@echo "  format        - 代码格式化"
	@echo "  type-check    - 类型检查"
	@echo ""
	@echo "🚀 运行服务:"
	@echo "  run-api       - 启动API服务"
	@echo "  run-web       - 启动Web界面"
	@echo "  run-cli       - 运行CLI工具"
	@echo ""
	@echo "🐳 Docker:"
	@echo "  docker-up     - 启动Milvus服务"
	@echo "  docker-down   - 停止Milvus服务"
	@echo "  docker-logs   - 查看Milvus日志"
	@echo ""
	@echo "🔧 开发工具:"
	@echo "  init-env      - 初始化开发环境"
	@echo "  check-deps    - 检查依赖状态"
	@echo ""
	@echo "🕷️ 爬虫工具:"
	@echo "  scrape-nsfc   - 爬取NSFC数据 (测试用少量页面)"
	@echo "  scrape-demo   - 运行爬虫演示"
	@echo "  scrape-test   - 快速测试爬虫连接"

# 安装依赖
install:
	$(PYTHON) -m pip install -r requirements.txt

dev-install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .
	$(PYTHON) -m pip install pytest pytest-cov pytest-asyncio black flake8 mypy

# 测试
test:
	$(PYTHON) -m pytest tests/ -v

test-unit:
	$(PYTHON) -m pytest tests/ -v -m "not integration"

test-api:
	$(PYTHON) -m pytest tests/test_api.py -v

test-cov:
	$(PYTHON) -m pytest tests/ --cov=src --cov-report=html --cov-report=term

# 代码质量
lint:
	$(PYTHON) -m flake8 src/ tests/ --max-line-length=120 --ignore=E203,W503

format:
	$(PYTHON) -m black src/ tests/ --line-length=120

type-check:
	$(PYTHON) -m mypy src/ --ignore-missing-imports

# 运行服务
run-api:
	$(PYTHON) -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

run-web:
	streamlit run src/web/streamlit_app.py --server.port 8501 --server.address 0.0.0.0

run-cli:
	$(PYTHON) -m src.cli.cli --help

# Docker操作
docker-up:
	cd docker && $(DOCKER_COMPOSE) up -d
	@echo "⏳ 等待Milvus启动..."
	@$(SLEEP) 10
	@echo "✅ Milvus服务已启动"
	@echo "🌐 Attu管理界面: http://localhost:3000"

docker-down:
	cd docker && $(DOCKER_COMPOSE) down

docker-logs:
	cd docker && $(DOCKER_COMPOSE) logs -f standalone

# 开发环境初始化
init-env:
	@echo "🚀 初始化开发环境..."
ifeq ($(DETECTED_OS),Windows)
	@if not exist .env ( \
		copy .env.example .env && \
		echo "📄 已创建.env文件，请编辑添加API密钥" \
	)
else
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "📄 已创建.env文件，请编辑添加API密钥"; \
	fi
endif
	$(MAKE) dev-install
	$(MAKE) docker-up
	@echo "✅ 开发环境初始化完成！"
	@echo ""
	@echo "📝 下一步:"
	@echo "1. 编辑 .env 文件，添加API密钥"
	@echo "2. 运行 'make test' 确保一切正常"
	@echo "3. 运行 'make run-api' 启动API服务"
	@echo "4. 运行 'make run-web' 启动Web界面"

# 检查依赖
check-deps:
	@echo "🔍 检查Python环境..."
	@$(PYTHON) --version
	@echo "🔍 检查pip包..."
	@$(PYTHON) -m pip list | findstr /i "fastapi streamlit pymilvus loguru" 2>nul || $(PYTHON) -m pip list | grep -E "(fastapi|streamlit|pymilvus|loguru)"
	@echo "🔍 检查Docker..."
	@docker --version || echo "❌ Docker未安装"
	@echo "🔍 检查Docker Compose..."
	@$(DOCKER_COMPOSE) --version || echo "❌ Docker Compose未安装"

# 清理
clean:
	@echo "🧹 清理缓存和临时文件..."
ifeq ($(DETECTED_OS),Windows)
	@powershell -Command "Get-ChildItem -Path . -Include __pycache__ -Recurse -Directory | Remove-Item -Recurse -Force" 2>nul || true
	@powershell -Command "Get-ChildItem -Path . -Include *.pyc -Recurse -File | Remove-Item -Force" 2>nul || true
	@powershell -Command "Get-ChildItem -Path . -Include *.egg-info -Recurse -Directory | Remove-Item -Recurse -Force" 2>nul || true
	@powershell -Command "Get-ChildItem -Path . -Include .pytest_cache -Recurse -Directory | Remove-Item -Recurse -Force" 2>nul || true
	@powershell -Command "Get-ChildItem -Path . -Include .mypy_cache -Recurse -Directory | Remove-Item -Recurse -Force" 2>nul || true
	@powershell -Command "Remove-Item -Recurse -Force htmlcov, .coverage, dist, build, temp, logs" -ErrorAction SilentlyContinue 2>nul || true
else
	@find . -type d -name "__pycache__" -exec $(RMDIR) {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@find . -type d -name "*.egg-info" -exec $(RMDIR) {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec $(RMDIR) {} + 2>/dev/null || true
	@find . -type d -name ".mypy_cache" -exec $(RMDIR) {} + 2>/dev/null || true
	@$(RMDIR) htmlcov .coverage dist build temp logs 2>/dev/null || true
endif
	@echo "✅ 清理完成"

# 快速开发命令
dev: format lint type-check test
	@echo "✅ 开发检查完成"

# 部署前检查
pre-deploy: clean format lint type-check test-cov
	@echo "✅ 部署前检查完成"

# 示例命令
demo:
	@echo "🎯 运行演示..."
	$(PYTHON) -m src.cli.cli init
	$(PYTHON) -m src.cli.cli upload data/sample_docs/
	$(PYTHON) -m src.cli.cli query "什么是RAG技术？"

# 备份数据
backup:
	@echo "💾 备份Milvus数据..."
	cd docker && $(DOCKER_COMPOSE) exec standalone tar -czf /tmp/milvus_backup.tar.gz /var/lib/milvus
	cd docker && docker cp milvus-standalone:/tmp/milvus_backup.tar.gz ./milvus_backup_$(shell date +%Y%m%d_%H%M%S).tar.gz
	@echo "✅ 备份完成"

# 性能测试
benchmark:
	@echo "⚡ 运行性能测试..."
	@$(PYTHON) -c "import time; from src.embedding.embedder import EmbeddingManager; from src.utils.helpers import PerformanceTimer; manager = EmbeddingManager(); test_texts = ['这是测试文本'] * 10; exec('with PerformanceTimer(\"嵌入性能测试\"): result = manager.embed_documents(test_texts); print(f\"处理了 {len(test_texts)} 个文本\"); print(f\"生成了 {len(result.embeddings)} 个向量\")')"

# NSFC爬虫相关命令
scrape-test:
	@echo "🕷️ 快速测试NSFC爬虫连接..."
	$(PYTHON) examples/nsfc_demo.py --test

scrape-demo:
	@echo "🕷️ 运行NSFC爬虫演示..."
	$(PYTHON) examples/nsfc_demo.py --demo

scrape-nsfc:
	@echo "🕷️ 爬取NSFC数据 (限制3页用于测试)..."
	$(PYTHON) -m src.cli.cli scrape-nsfc --max-pages 3 --delay 1.0 --output-dir data/nsfc_test --auto-upload

scrape-nsfc-full:
	@echo "🕷️ 爬取NSFC全部数据 (谨慎使用)..."
	@echo "⚠️ 这将爬取所有页面，可能需要很长时间"
ifeq ($(DETECTED_OS),Windows)
	@set /p confirm="确认继续? [y/N] " && if "$$confirm"=="y" ( \
		$(PYTHON) -m src.cli.cli scrape-nsfc --delay 2.0 --output-dir data/nsfc_full --auto-upload \
	) else (exit 1)
else
	@read -p "确认继续? [y/N] " confirm && [ "$$confirm" = "y" ] || exit 1
	$(PYTHON) -m src.cli.cli scrape-nsfc --delay 2.0 --output-dir data/nsfc_full --auto-upload
endif