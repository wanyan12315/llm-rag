from typing import List, Dict, Any, Optional, Iterator, AsyncIterator
from dataclasses import dataclass
import httpx
import asyncio
import json
import time

from loguru import logger
from src.utils.helpers import get_config, retry_on_failure
from src.retrieval.retriever import RetrievalResult
from src.vector_store.milvus_store import SearchHit


@dataclass
class GenerationResult:
    """生成结果数据结构"""
    question: str
    answer: str
    sources: List[SearchHit]
    retrieval_result: Optional[RetrievalResult] = None
    generation_time: float = 0.0
    total_time: float = 0.0
    model: str = ""
    token_usage: Optional[Dict[str, int]] = None


@dataclass
class ChatMessage:
    """聊天消息数据结构"""
    role: str  # system, user, assistant
    content: str


class KimiLLMClient:
    """Kimi (月之暗面) LLM客户端"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "moonshot-v1-8k",
        api_base: str = "https://api.moonshot.cn/v1",
        max_tokens: int = 4096,
        temperature: float = 0.7,
        max_retries: int = 3,
        timeout: int = 60
    ):
        self.api_key = api_key or get_config("api_keys.kimi_api_key")
        self.model = model or get_config("llm.model", "moonshot-v1-8k")
        self.api_base = api_base.rstrip('/')
        self.max_tokens = max_tokens or get_config("llm.max_tokens", 4096)
        self.temperature = temperature or get_config("llm.temperature", 0.7)
        self.max_retries = max_retries or get_config("llm.max_retries", 3)
        self.timeout = timeout
        
        if not self.api_key:
            raise ValueError("Kimi API密钥未设置")
        
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        logger.info(f"Kimi LLM客户端初始化: model={self.model}")
    
    @retry_on_failure(max_retries=3, delay=1.0)
    def generate(
        self,
        messages: List[ChatMessage],
        stream: bool = False,
        **kwargs
    ) -> str:
        """生成文本回复"""
        try:
            payload = {
                "model": self.model,
                "messages": [{"role": msg.role, "content": msg.content} for msg in messages],
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
                "stream": stream
            }
            
            # 移除None值
            payload = {k: v for k, v in payload.items() if v is not None}
            
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.api_base}/chat/completions",
                    headers=self.headers,
                    json=payload
                )
                response.raise_for_status()
                
                data = response.json()
                
                if "choices" in data and len(data["choices"]) > 0:
                    content = data["choices"][0]["message"]["content"]
                    return content.strip()
                else:
                    raise ValueError("API返回格式异常")
                    
        except httpx.HTTPStatusError as e:
            logger.error(f"Kimi API HTTP错误: {e.response.status_code} - {e.response.text}")
            raise Exception(f"LLM API调用失败: HTTP {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error(f"Kimi API请求错误: {str(e)}")
            raise Exception(f"LLM API请求失败: {str(e)}")
        except Exception as e:
            logger.error(f"LLM生成错误: {str(e)}")
            raise
    
    def generate_stream(self, messages: List[ChatMessage], **kwargs) -> Iterator[str]:
        """流式生成文本"""
        try:
            payload = {
                "model": self.model,
                "messages": [{"role": msg.role, "content": msg.content} for msg in messages],
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
                "stream": True
            }
            
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST",
                    f"{self.api_base}/chat/completions",
                    headers=self.headers,
                    json=payload
                ) as response:
                    response.raise_for_status()
                    
                    for line in response.iter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                break
                            
                            try:
                                data = json.loads(data_str)
                                if "choices" in data and len(data["choices"]) > 0:
                                    delta = data["choices"][0].get("delta", {})
                                    if "content" in delta:
                                        yield delta["content"]
                            except json.JSONDecodeError:
                                continue
                                
        except Exception as e:
            logger.error(f"流式生成失败: {str(e)}")
            raise
    
    async def generate_async(
        self,
        messages: List[ChatMessage],
        **kwargs
    ) -> str:
        """异步生成文本"""
        try:
            payload = {
                "model": self.model,
                "messages": [{"role": msg.role, "content": msg.content} for msg in messages],
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
                "stream": False
            }
            
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.api_base}/chat/completions",
                    headers=self.headers,
                    json=payload
                )
                response.raise_for_status()
                
                data = response.json()
                
                if "choices" in data and len(data["choices"]) > 0:
                    content = data["choices"][0]["message"]["content"]
                    return content.strip()
                else:
                    raise ValueError("API返回格式异常")
                    
        except Exception as e:
            logger.error(f"异步生成失败: {str(e)}")
            raise


class PromptTemplate:
    """提示词模板管理器"""
    
    # 系统提示词
    SYSTEM_PROMPT = """你是一个专业的AI助手，能够基于提供的文档内容回答用户问题。

请遵循以下原则：
1. 仅基于提供的文档内容进行回答，不要编造信息
2. 如果文档中没有相关信息，请明确说明
3. 回答要准确、简洁、有条理
4. 适当引用文档中的关键信息
5. 使用中文回答

请根据以下文档内容回答用户的问题。"""

    # RAG回答模板
    RAG_TEMPLATE = """基于以下文档内容，请回答用户的问题：

文档内容：
{context}

用户问题：{question}

请基于上述文档内容进行回答："""
    
    # 无相关文档模板
    NO_CONTEXT_TEMPLATE = """很抱歉，我没有找到与您的问题相关的文档内容。

您的问题：{question}

建议：
1. 尝试使用不同的关键词重新提问
2. 确认问题是否在已上传的文档范围内
3. 检查问题的表述是否清晰

如果您需要上传新的文档，请使用文档上传功能。"""
    
    @classmethod
    def build_rag_prompt(cls, question: str, context_chunks: List[SearchHit]) -> List[ChatMessage]:
        """构建RAG提示词"""
        if not context_chunks:
            # 没有相关文档
            content = cls.NO_CONTEXT_TEMPLATE.format(question=question)
            return [
                ChatMessage(role="system", content=cls.SYSTEM_PROMPT),
                ChatMessage(role="user", content=content)
            ]
        
        # 构建上下文
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            source_info = f"[文档{i}]"
            if chunk.metadata.get("filename"):
                source_info += f" 来源：{chunk.metadata['filename']}"
            
            context_parts.append(f"{source_info}\n{chunk.content}")
        
        context = "\n\n".join(context_parts)
        
        # 构建完整提示词
        user_content = cls.RAG_TEMPLATE.format(
            context=context,
            question=question
        )
        
        return [
            ChatMessage(role="system", content=cls.SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_content)
        ]
    
    @classmethod
    def build_chat_prompt(cls, question: str, chat_history: List[ChatMessage] = None) -> List[ChatMessage]:
        """构建聊天提示词"""
        messages = [ChatMessage(role="system", content=cls.SYSTEM_PROMPT)]
        
        # 添加聊天历史
        if chat_history:
            messages.extend(chat_history)
        
        # 添加当前问题
        messages.append(ChatMessage(role="user", content=question))
        
        return messages


class RAGGenerator:
    """RAG生成器 - 结合检索和生成"""
    
    def __init__(
        self,
        llm_client: Optional[KimiLLMClient] = None,
        max_context_length: int = 8000,
        min_similarity_score: float = 0.3
    ):
        self.llm_client = llm_client or KimiLLMClient()
        self.max_context_length = max_context_length
        self.min_similarity_score = min_similarity_score
        
        logger.info("RAG生成器初始化完成")
    
    def generate_answer(
        self,
        question: str,
        retrieval_result: RetrievalResult,
        stream: bool = False,
        **kwargs
    ) -> GenerationResult:
        """生成RAG回答"""
        start_time = time.time()
        
        try:
            # 过滤低质量检索结果 - 详细日志
            logger.debug(f"=== 生成阶段过滤分析 ===")
            logger.debug(f"原始搜索结果: {len(retrieval_result.hits)} 个")
            for i, hit in enumerate(retrieval_result.hits):
                logger.debug(f"  结果{i+1}: score={hit.score:.4f}, content='{hit.content[:50]}...'")
            
            relevant_chunks = [
                hit for hit in retrieval_result.hits
                if hit.score >= self.min_similarity_score
            ]
            
            logger.debug(f"阈值: {self.min_similarity_score}")
            logger.debug(f"通过过滤: {len(relevant_chunks)} 个")
            for i, hit in enumerate(relevant_chunks):
                logger.debug(f"  保留{i+1}: score={hit.score:.4f}")
            
            logger.info(f"开始生成回答: 问题='{question}', 相关文档={len(relevant_chunks)}个")
            
            # 限制上下文长度
            filtered_chunks = self._filter_chunks_by_length(relevant_chunks)
            
            # 构建提示词
            messages = PromptTemplate.build_rag_prompt(question, filtered_chunks)
            
            generation_start = time.time()
            
            if stream:
                # 流式生成（这里简化处理，实际使用时需要特殊处理）
                answer_parts = []
                for chunk in self.llm_client.generate_stream(messages, **kwargs):
                    answer_parts.append(chunk)
                answer = "".join(answer_parts)
            else:
                # 标准生成
                answer = self.llm_client.generate(messages, **kwargs)
            
            generation_time = time.time() - generation_start
            total_time = time.time() - start_time
            
            result = GenerationResult(
                question=question,
                answer=answer,
                sources=filtered_chunks,
                retrieval_result=retrieval_result,
                generation_time=generation_time,
                total_time=total_time,
                model=self.llm_client.model
            )
            
            logger.info(f"回答生成完成: 生成耗时={generation_time:.2f}s, 总耗时={total_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"生成回答失败: {str(e)}")
            # 返回错误结果
            return GenerationResult(
                question=question,
                answer=f"抱歉，生成回答时出现错误: {str(e)}",
                sources=[],
                retrieval_result=retrieval_result,
                generation_time=0.0,
                total_time=time.time() - start_time,
                model=self.llm_client.model
            )
    
    def _filter_chunks_by_length(self, chunks: List[SearchHit]) -> List[SearchHit]:
        """根据长度限制过滤文档块"""
        filtered_chunks = []
        total_length = 0
        
        for chunk in chunks:
            chunk_length = len(chunk.content)
            
            if total_length + chunk_length <= self.max_context_length:
                filtered_chunks.append(chunk)
                total_length += chunk_length
            else:
                # 如果还有空间，截断当前块
                remaining_space = self.max_context_length - total_length
                if remaining_space > 100:  # 至少保留100字符
                    truncated_content = chunk.content[:remaining_space-3] + "..."
                    truncated_chunk = SearchHit(
                        id=chunk.id,
                        score=chunk.score,
                        content=truncated_content,
                        metadata=chunk.metadata,
                        doc_id=chunk.doc_id,
                        chunk_index=chunk.chunk_index
                    )
                    filtered_chunks.append(truncated_chunk)
                break
        
        logger.debug(f"=== 长度过滤 ===")
        logger.debug(f"长度过滤前: {len(chunks)} 个块")
        logger.debug(f"长度过滤后: {len(filtered_chunks)} 个块")
        logger.debug(f"总长度: {total_length} 字符")
        return filtered_chunks
    
    async def generate_answer_async(
        self,
        question: str,
        retrieval_result: RetrievalResult,
        **kwargs
    ) -> GenerationResult:
        """异步生成RAG回答"""
        start_time = time.time()
        
        try:
            # 过滤和准备上下文
            relevant_chunks = [
                hit for hit in retrieval_result.hits
                if hit.score >= self.min_similarity_score
            ]
            
            filtered_chunks = self._filter_chunks_by_length(relevant_chunks)
            messages = PromptTemplate.build_rag_prompt(question, filtered_chunks)
            
            generation_start = time.time()
            answer = await self.llm_client.generate_async(messages, **kwargs)
            generation_time = time.time() - generation_start
            
            return GenerationResult(
                question=question,
                answer=answer,
                sources=filtered_chunks,
                retrieval_result=retrieval_result,
                generation_time=generation_time,
                total_time=time.time() - start_time,
                model=self.llm_client.model
            )
            
        except Exception as e:
            logger.error(f"异步生成回答失败: {str(e)}")
            return GenerationResult(
                question=question,
                answer=f"抱歉，生成回答时出现错误: {str(e)}",
                sources=[],
                retrieval_result=retrieval_result,
                generation_time=0.0,
                total_time=time.time() - start_time,
                model=self.llm_client.model
            )
    
    def chat(
        self,
        question: str,
        chat_history: List[ChatMessage] = None,
        **kwargs
    ) -> str:
        """简单聊天（不使用RAG）"""
        try:
            messages = PromptTemplate.build_chat_prompt(question, chat_history)
            return self.llm_client.generate(messages, **kwargs)
        except Exception as e:
            logger.error(f"聊天生成失败: {str(e)}")
            return f"抱歉，聊天时出现错误: {str(e)}"
    
    def update_config(
        self,
        max_context_length: Optional[int] = None,
        min_similarity_score: Optional[float] = None
    ):
        """更新配置"""
        if max_context_length is not None:
            self.max_context_length = max_context_length
        if min_similarity_score is not None:
            self.min_similarity_score = min_similarity_score
        
        logger.info(f"生成器配置已更新: max_context={self.max_context_length}, min_score={self.min_similarity_score}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取生成器统计信息"""
        return {
            "model": self.llm_client.model,
            "max_context_length": self.max_context_length,
            "min_similarity_score": self.min_similarity_score,
            "max_tokens": self.llm_client.max_tokens,
            "temperature": self.llm_client.temperature
        }