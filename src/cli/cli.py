import click
import json
import time
from pathlib import Path
from typing import List, Optional, Dict
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from loguru import logger
from src.document_loader.loader import DocumentLoader
from src.embedding.embedder import EmbeddingManager
from src.vector_store.milvus_store import MilvusVectorStore
from src.retrieval.retriever import HybridRetriever
from src.generation.generator import RAGGenerator
from src.utils.helpers import get_config, Logger, PerformanceTimer
from src.scrapers.nsfc_scraper import NSFCScraper
from src.scrapers.data_processor import NSFCDataProcessor, process_nsfc_data


class RAGSystem:
    """RAG系统管理类"""
    
    def __init__(self):
        self.document_loader = None
        self.embedding_manager = None
        self.vector_store = None
        self.retriever = None
        self.generator = None
        self.initialized = False
    
    def initialize(self, force_reconnect: bool = False):
        """初始化系统组件"""
        try:
            if self.initialized and not force_reconnect:
                return True
            
            click.echo("🚀 初始化RAG系统...")
            
            # 初始化文档加载器
            chunk_size = get_config("document.chunk_size", 512)
            chunk_overlap = get_config("document.chunk_overlap", 50)
            self.document_loader = DocumentLoader(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            click.echo("✅ 文档加载器初始化完成")
            
            # 初始化嵌入管理器
            self.embedding_manager = EmbeddingManager(provider="siliconflow")
            click.echo("✅ 嵌入管理器初始化完成")
            
            # 初始化向量存储
            self.vector_store = MilvusVectorStore()
            if not self.vector_store.initialize():
                raise Exception("Milvus连接失败")
            click.echo("✅ Milvus向量存储初始化完成")
            
            # 初始化检索器
            self.retriever = HybridRetriever(
                vector_store=self.vector_store,
                embedding_manager=self.embedding_manager
            )
            click.echo("✅ 混合检索器初始化完成")
            
            # 初始化生成器
            self.generator = RAGGenerator()
            click.echo("✅ RAG生成器初始化完成")
            
            self.initialized = True
            click.echo("🎉 系统初始化完成!")
            return True
            
        except Exception as e:
            click.echo(f"❌ 系统初始化失败: {str(e)}", err=True)
            return False
    
    def health_check(self):
        """健康检查"""
        if not self.initialized:
            return {"status": "未初始化"}
        
        health_info = {
            "系统状态": "正常" if self.initialized else "异常",
            "Milvus连接": "正常" if self.vector_store.is_connected else "异常",
        }
        
        try:
            stats = self.vector_store.get_collection_stats()
            health_info["文档数量"] = stats.get("entity_count", 0)
        except:
            health_info["文档数量"] = "未知"
        
        return health_info


# 全局RAG系统实例
rag_system = RAGSystem()


@click.group()
@click.option('--config', '-c', type=click.Path(exists=True), help='配置文件路径')
@click.option('--verbose', '-v', is_flag=True, help='详细输出')
@click.pass_context
def cli(ctx, config, verbose):
    """LLM RAG 智能问答系统命令行工具"""
    ctx.ensure_object(dict)
    ctx.obj['verbose'] = verbose
    
    # 设置日志级别
    log_level = "DEBUG" if verbose else "INFO"
    Logger.setup_logger(log_level=log_level)
    
    if config:
        click.echo(f"使用配置文件: {config}")


@cli.command()
@click.pass_context
def init(ctx):
    """初始化系统"""
    verbose = ctx.obj.get('verbose', False)
    
    if verbose:
        click.echo("开始系统初始化...")
    
    success = rag_system.initialize(force_reconnect=True)
    
    if success:
        click.echo("✅ 系统初始化成功")
        exit_code = 0
    else:
        click.echo("❌ 系统初始化失败", err=True)
        exit_code = 1
    
    ctx.exit(exit_code)


@cli.command()
@click.pass_context
def status(ctx):
    """检查系统状态"""
    if not rag_system.initialize():
        click.echo("❌ 系统未就绪", err=True)
        ctx.exit(1)
    
    health_info = rag_system.health_check()
    
    click.echo("\n📊 系统状态:")
    for key, value in health_info.items():
        status_icon = "✅" if value in ["正常", "正常"] else "⚠️" if value == "未知" else "❌"
        click.echo(f"  {status_icon} {key}: {value}")
    
    # 详细统计信息
    try:
        stats = rag_system.vector_store.get_collection_stats()
        click.echo(f"\n📈 详细统计:")
        click.echo(f"  📚 集合名称: {stats.get('collection_name', 'N/A')}")
        click.echo(f"  📄 文档块数: {stats.get('entity_count', 0)}")
        click.echo(f"  🔢 向量维度: {stats.get('dimension', 'N/A')}")
        click.echo(f"  📐 索引类型: {stats.get('index_type', 'N/A')}")
    except Exception as e:
        click.echo(f"⚠️ 无法获取详细统计: {str(e)}")


@cli.command()
@click.argument('file_path', type=click.Path(exists=True))
@click.option('--recursive', '-r', is_flag=True, help='递归处理目录')
@click.pass_context
def upload(ctx, file_path, recursive):
    """上传文档"""
    if not rag_system.initialize():
        click.echo("❌ 系统未就绪", err=True)
        ctx.exit(1)
    
    file_path = Path(file_path)
    
    try:
        if file_path.is_file():
            # 处理单个文件
            _upload_single_file(file_path)
        elif file_path.is_dir():
            # 处理目录
            _upload_directory(file_path, recursive)
        else:
            click.echo(f"❌ 无效路径: {file_path}", err=True)
            ctx.exit(1)
            
    except Exception as e:
        click.echo(f"❌ 上传失败: {str(e)}", err=True)
        ctx.exit(1)


def _upload_single_file(file_path: Path):
    """上传单个文件"""
    click.echo(f"📤 上传文件: {file_path.name}")
    
    with PerformanceTimer("文档处理"):
        # 加载并分块
        chunks = rag_system.document_loader.load_and_chunk_document(str(file_path))
        click.echo(f"  📝 文档分块: {len(chunks)} 个")
        
        # 生成嵌入
        texts = [chunk.content for chunk in chunks]
        with click.progressbar(length=len(texts), label="生成嵌入向量") as bar:
            embedding_result = rag_system.embedding_manager.embed_documents(texts)
            bar.update(len(texts))
        
        # 插入数据库
        with click.progressbar(length=len(chunks), label="插入向量库") as bar:
            insert_result = rag_system.vector_store.insert_documents(chunks, embedding_result.embeddings)
            bar.update(len(chunks))
        
        if insert_result.success:
            click.echo(f"✅ 上传成功: {file_path.name} ({len(chunks)} 个块)")
            
            # 重建稀疏索引
            click.echo("🔄 重建检索索引...")
            rag_system.retriever.build_sparse_index(force_rebuild=True)
            click.echo("✅ 索引重建完成")
        else:
            raise Exception(f"插入失败: {insert_result.error}")


def _upload_directory(dir_path: Path, recursive: bool):
    """上传目录中的文档"""
    click.echo(f"📁 处理目录: {dir_path}")
    
    # 获取支持的文件格式
    supported_formats = set(get_config("document.supported_formats", [".pdf", ".txt", ".md"]))
    
    # 查找文件
    pattern = "**/*" if recursive else "*"
    files = []
    
    for file_path in dir_path.glob(pattern):
        if file_path.is_file() and file_path.suffix.lower() in supported_formats:
            files.append(file_path)
    
    if not files:
        click.echo("⚠️ 未找到支持的文档文件")
        return
    
    click.echo(f"📄 找到 {len(files)} 个文件")
    
    # 处理每个文件
    success_count = 0
    with click.progressbar(files, label="处理文件") as bar:
        for file_path in bar:
            try:
                _upload_single_file(file_path)
                success_count += 1
            except Exception as e:
                click.echo(f"\n❌ 文件处理失败 {file_path.name}: {str(e)}")
    
    click.echo(f"✅ 批量上传完成: {success_count}/{len(files)} 个文件成功")
    
    if success_count > 0:
        click.echo("🔄 重建检索索引...")
        rag_system.retriever.build_sparse_index(force_rebuild=True)
        click.echo("✅ 索引重建完成")


@cli.command()
@click.argument('question')
@click.option('--top-k', '-k', default=5, help='检索文档数量')
@click.option('--method', '-m', default='hybrid', type=click.Choice(['dense', 'sparse', 'hybrid']), help='检索方法')
@click.option('--output', '-o', type=click.Choice(['simple', 'detailed', 'json']), default='simple', help='输出格式')
@click.pass_context
def query(ctx, question, top_k, method, output):
    """查询问答"""
    if not rag_system.initialize():
        click.echo("❌ 系统未就绪", err=True)
        ctx.exit(1)
    
    try:
        click.echo(f"🔍 查询: {question}")
        
        with PerformanceTimer("查询处理"):
            # 检索相关文档
            retrieval_result = rag_system.retriever.search(
                query=question,
                top_k=top_k,
                method=method
            )
            
            # 生成回答
            generation_result = rag_system.generator.generate_answer(
                question=question,
                retrieval_result=retrieval_result
            )
        
        # 输出结果
        if output == 'json':
            _output_json_result(generation_result)
        elif output == 'detailed':
            _output_detailed_result(generation_result)
        else:
            _output_simple_result(generation_result)
            
    except Exception as e:
        click.echo(f"❌ 查询失败: {str(e)}", err=True)
        ctx.exit(1)


def _output_simple_result(result):
    """简单格式输出"""
    click.echo(f"\n💬 问题: {result.question}")
    click.echo(f"🤖 回答: {result.answer}")
    click.echo(f"⏱️  耗时: {result.total_time:.2f}秒")
    
    if result.sources:
        click.echo(f"📚 参考文档: {len(result.sources)} 个")


def _output_detailed_result(result):
    """详细格式输出"""
    click.echo(f"\n" + "="*60)
    click.echo(f"💬 问题: {result.question}")
    click.echo(f"🤖 回答: {result.answer}")
    click.echo(f"⏱️  总耗时: {result.total_time:.2f}秒")
    click.echo(f"🔍 检索耗时: {result.retrieval_result.retrieval_time:.2f}秒")
    click.echo(f"🎯 生成耗时: {result.generation_time:.2f}秒")
    click.echo(f"📊 检索方法: {result.retrieval_result.method}")
    
    if result.sources:
        click.echo(f"\n📚 参考文档 ({len(result.sources)} 个):")
        for i, source in enumerate(result.sources, 1):
            click.echo(f"\n  📄 文档 {i} (相似度: {source.score:.3f})")
            filename = source.metadata.get('filename', '未知文件')
            click.echo(f"     📁 文件: {filename}")
            click.echo(f"     📝 内容: {source.content[:200]}...")
    else:
        click.echo("\n⚠️ 未找到相关文档")


def _output_json_result(result):
    """JSON格式输出"""
    output_data = {
        "question": result.question,
        "answer": result.answer,
        "total_time": result.total_time,
        "generation_time": result.generation_time,
        "retrieval_time": result.retrieval_result.retrieval_time if result.retrieval_result else 0,
        "method": result.retrieval_result.method if result.retrieval_result else "unknown",
        "sources": [
            {
                "id": source.id,
                "content": source.content,
                "score": source.score,
                "metadata": source.metadata,
                "doc_id": source.doc_id,
                "chunk_index": source.chunk_index
            }
            for source in result.sources
        ]
    }
    
    click.echo(json.dumps(output_data, ensure_ascii=False, indent=2))


@cli.command()
@click.pass_context
def chat(ctx):
    """交互式聊天"""
    if not rag_system.initialize():
        click.echo("❌ 系统未就绪", err=True)
        ctx.exit(1)
    
    click.echo("💬 进入交互式聊天模式")
    click.echo("💡 输入 'quit', 'exit' 或 Ctrl+C 退出")
    click.echo("💡 输入 'help' 查看帮助")
    click.echo("-" * 50)
    
    while True:
        try:
            question = click.prompt("🤔 您的问题", type=str)
            
            if question.lower() in ['quit', 'exit']:
                break
            elif question.lower() == 'help':
                _show_chat_help()
                continue
            elif question.strip() == '':
                continue
            
            # 处理查询
            try:
                with PerformanceTimer("查询处理", verbose=False):
                    retrieval_result = rag_system.retriever.search(
                        query=question,
                        top_k=5,
                        method='hybrid'
                    )
                    
                    generation_result = rag_system.generator.generate_answer(
                        question=question,
                        retrieval_result=retrieval_result
                    )
                
                click.echo(f"\n🤖 {generation_result.answer}")
                
                if generation_result.sources:
                    click.echo(f"📚 参考了 {len(generation_result.sources)} 个文档片段")
                else:
                    click.echo("⚠️ 未找到相关文档")
                
                click.echo(f"⏱️ 耗时: {generation_result.total_time:.2f}秒\n")
                
            except Exception as e:
                click.echo(f"❌ 查询出错: {str(e)}\n")
        
        except (KeyboardInterrupt, EOFError):
            break
    
    click.echo("\n👋 再见!")


def _show_chat_help():
    """显示聊天帮助"""
    help_text = """
💡 聊天模式帮助:
  - 直接输入问题进行查询
  - 'quit' 或 'exit': 退出聊天
  - 'help': 显示此帮助
  - Ctrl+C: 强制退出
    """
    click.echo(help_text)


@cli.command()
@click.argument('doc_id')
@click.pass_context
def delete(ctx, doc_id):
    """删除文档"""
    if not rag_system.initialize():
        click.echo("❌ 系统未就绪", err=True)
        ctx.exit(1)
    
    try:
        success = rag_system.vector_store.delete_by_doc_id(doc_id)
        
        if success:
            click.echo(f"✅ 文档删除成功: {doc_id}")
            
            # 重建索引
            click.echo("🔄 重建检索索引...")
            rag_system.retriever.build_sparse_index(force_rebuild=True)
            click.echo("✅ 索引重建完成")
        else:
            click.echo(f"❌ 文档删除失败或不存在: {doc_id}", err=True)
            ctx.exit(1)
            
    except Exception as e:
        click.echo(f"❌ 删除文档失败: {str(e)}", err=True)
        ctx.exit(1)


@cli.command()
@click.pass_context
def rebuild_index(ctx):
    """重建检索索引"""
    if not rag_system.initialize():
        click.echo("❌ 系统未就绪", err=True)
        ctx.exit(1)
    
    try:
        click.echo("🔄 开始重建检索索引...")
        
        with PerformanceTimer("索引重建"):
            rag_system.retriever.build_sparse_index(force_rebuild=True)
        
        click.echo("✅ 索引重建完成")
        
    except Exception as e:
        click.echo(f"❌ 索引重建失败: {str(e)}", err=True)
        ctx.exit(1)


@cli.command()
@click.option('--max-pages', '-p', default=None, type=int, help='最大爬取页数 (默认全部)')
@click.option('--delay', '-d', default=1.0, type=float, help='请求间隔秒数')
@click.option('--use-selenium', is_flag=True, help='使用Selenium处理JavaScript')
@click.option('--output-dir', '-o', default='data/nsfc_docs', help='输出目录')
@click.option('--auto-upload', is_flag=True, help='爬取后自动上传到RAG系统')
@click.pass_context
def scrape_nsfc(ctx, max_pages, delay, use_selenium, output_dir, auto_upload):
    """爬取NSFC国家自然科学基金委员会数据"""
    
    click.echo("🕷️ 开始爬取NSFC数据...")
    click.echo(f"📄 最大页数: {max_pages if max_pages else '全部'}")
    click.echo(f"⏱️ 请求间隔: {delay}秒")
    click.echo(f"🌐 使用Selenium: {'是' if use_selenium else '否'}")
    click.echo(f"📁 输出目录: {output_dir}")
    
    try:
        import asyncio
        
        async def run_scraper():
            # 配置爬虫
            scraper_config = {
                'max_pages': max_pages,
                'delay': delay,
                'use_selenium': use_selenium
            }
            
            # 爬取数据
            async with NSFCScraper(**scraper_config) as scraper:
                documents = await scraper.scrape_all_pages()
                
                if not documents:
                    click.echo("⚠️ 未爬取到任何数据")
                    return None
                
                click.echo(f"✅ 爬取完成，共获得 {len(documents)} 个文档")
                
                # 保存原始数据
                await scraper.save_to_files(documents, output_dir)
                
                # 处理数据
                click.echo("🔄 处理数据...")
                processed_data = await process_nsfc_data(documents, f"{output_dir}_processed")
                
                click.echo(f"✅ 数据处理完成:")
                click.echo(f"  📊 总文档: {len(processed_data['documents'])}")
                click.echo(f"  🧩 总块数: {len(processed_data['chunks'])}")
                
                return processed_data
        
        # 运行爬虫
        processed_data = asyncio.run(run_scraper())
        
        if not processed_data:
            ctx.exit(1)
        
        # 自动上传到RAG系统
        if auto_upload:
            click.echo("\n🚀 自动上传到RAG系统...")
            
            if not rag_system.initialize():
                click.echo("❌ RAG系统未就绪", err=True)
                ctx.exit(1)
            
            _upload_nsfc_data(processed_data['rag_documents'])
            
    except Exception as e:
        click.echo(f"❌ 爬取失败: {str(e)}", err=True)
        ctx.exit(1)


@cli.command()
@click.argument('data_file', type=click.Path(exists=True))
@click.pass_context  
def upload_nsfc(ctx, data_file):
    """上传已处理的NSFC数据到RAG系统"""
    
    if not rag_system.initialize():
        click.echo("❌ 系统未就绪", err=True)
        ctx.exit(1)
    
    try:
        click.echo(f"📤 上传NSFC数据: {data_file}")
        
        # 读取处理后的数据
        with open(data_file, 'r', encoding='utf-8') as f:
            if data_file.endswith('chunks.json'):
                chunks_data = json.load(f)
                # 转换为RAG格式
                rag_documents = []
                for chunk in chunks_data:
                    rag_doc = {
                        'content': chunk['content'],
                        'doc_id': chunk['doc_id'],
                        'chunk_id': chunk['chunk_id'],
                        'title': chunk['metadata'].get('title', ''),
                        'source': 'NSFC',
                        'url': chunk['metadata'].get('url', ''),
                        'date': chunk['metadata'].get('date', ''),
                        'category': chunk['metadata'].get('category', ''),
                        'metadata': json.dumps(chunk['metadata'], ensure_ascii=False)
                    }
                    rag_documents.append(rag_doc)
            else:
                # 假设是RAG格式数据
                rag_documents = json.load(f)
        
        _upload_nsfc_data(rag_documents)
        
    except Exception as e:
        click.echo(f"❌ 上传失败: {str(e)}", err=True)
        ctx.exit(1)


def _upload_nsfc_data(rag_documents: List[Dict]):
    """上传NSFC数据到RAG系统"""
    click.echo(f"📊 准备上传 {len(rag_documents)} 个文档块...")
    
    try:
        # 准备数据
        texts = [doc['content'] for doc in rag_documents]
        
        # 创建文档块对象
        from src.document_loader.loader import DocumentChunk
        
        chunks = []
        for doc in rag_documents:
            chunk = DocumentChunk(
                content=doc['content'],
                doc_id=doc['doc_id'],
                chunk_index=doc.get('chunk_id', '').split('_')[-1] if '_' in doc.get('chunk_id', '') else 0,
                metadata={
                    'title': doc.get('title', ''),
                    'source': doc.get('source', 'NSFC'),
                    'url': doc.get('url', ''),
                    'date': doc.get('date', ''),
                    'category': doc.get('category', ''),
                    'filename': f"nsfc_{doc.get('doc_id', '')}.md"
                }
            )
            chunks.append(chunk)
        
        # 批量生成嵌入
        click.echo("🔮 生成嵌入向量...")
        with click.progressbar(length=len(texts), label="嵌入生成") as bar:
            embedding_result = rag_system.embedding_manager.embed_documents(texts)
            bar.update(len(texts))
        
        if not embedding_result.success:
            raise Exception(f"嵌入生成失败: {embedding_result.error}")
        
        # 批量插入数据库
        click.echo("💾 插入向量数据库...")
        with click.progressbar(length=len(chunks), label="数据插入") as bar:
            insert_result = rag_system.vector_store.insert_documents(chunks, embedding_result.embeddings)
            bar.update(len(chunks))
        
        if not insert_result.success:
            raise Exception(f"数据插入失败: {insert_result.error}")
        
        click.echo(f"✅ NSFC数据上传成功: {len(chunks)} 个文档块")
        
        # 重建稀疏索引
        click.echo("🔄 重建检索索引...")
        rag_system.retriever.build_sparse_index(force_rebuild=True)
        click.echo("✅ 索引重建完成")
        
        # 显示统计信息
        stats = rag_system.vector_store.get_collection_stats()
        click.echo(f"\n📈 数据库统计:")
        click.echo(f"  📄 总文档块: {stats.get('entity_count', 0)}")
        
    except Exception as e:
        click.echo(f"❌ 上传过程出错: {str(e)}", err=True)
        raise


def main():
    """主函数"""
    try:
        cli()
    except KeyboardInterrupt:
        click.echo("\n👋 用户中断，退出程序")
        sys.exit(0)
    except Exception as e:
        click.echo(f"❌ 程序异常: {str(e)}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()