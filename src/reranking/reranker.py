"""
重排序器实现 - 提供多种重排序策略
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import time
from collections import Counter

from loguru import logger

from src.vector_store.milvus_store import SearchHit
from src.embedding.embedder import EmbeddingManager
from src.utils.helpers import get_config, PerformanceTimer


@dataclass
class RerankResult:
    """重排序结果"""
    query: str
    reranked_hits: List[SearchHit]
    original_hits: List[SearchHit]
    rerank_time: float
    method: str
    scores: List[float]


class BaseReranker(ABC):
    """重排序器基类"""
    
    @abstractmethod
    def rerank(self, query: str, hits: List[SearchHit], top_k: int = None) -> RerankResult:
        """重排序接口"""
        pass


class BM25Reranker(BaseReranker):
    """BM25重排序器 - 基于词频和逆文档频率"""
    
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.idf_cache = {}
        self.avg_doc_len = 0
        self.doc_freqs = {}
        
        # 停用词
        self.stop_words = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都',
            '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你',
            '会', '着', '没有', '看', '好', '自己', '这', '那', '它', '他',
            '她', '我们', '你们', '他们', '什么', '怎么', '为什么', '哪里'
        }
        
        logger.info(f"BM25重排序器初始化: k1={k1}, b={b}")
    
    def _tokenize(self, text: str) -> List[str]:
        """中文分词"""
        tokens = list(jieba.cut(text, cut_all=False))
        return [t for t in tokens if t not in self.stop_words and len(t.strip()) > 1]
    
    def _compute_idf(self, documents: List[str]) -> Dict[str, float]:
        """计算IDF值"""
        doc_count = len(documents)
        all_tokens = set()
        
        # 收集所有tokens
        doc_tokens_list = []
        for doc in documents:
            tokens = self._tokenize(doc)
            doc_tokens_list.append(set(tokens))
            all_tokens.update(tokens)
        
        # 计算每个token的文档频率
        idf_dict = {}
        for token in all_tokens:
            df = sum(1 for doc_tokens in doc_tokens_list if token in doc_tokens)
            idf_dict[token] = np.log((doc_count - df + 0.5) / (df + 0.5))
        
        return idf_dict
    
    def _bm25_score(self, query_tokens: List[str], doc_tokens: List[str], doc_len: int, idf_dict: Dict[str, float]) -> float:
        """计算BM25分数"""
        score = 0.0
        
        for token in query_tokens:
            if token not in idf_dict:
                continue
                
            # 词频
            tf = doc_tokens.count(token)
            if tf == 0:
                continue
            
            # IDF值
            idf = idf_dict[token]
            
            # BM25公式
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
            score += idf * (numerator / denominator)
        
        return score
    
    def rerank(self, query: str, hits: List[SearchHit], top_k: int = None) -> RerankResult:
        """使用BM25重排序"""
        start_time = time.time()
        
        if not hits:
            return RerankResult(
                query=query,
                reranked_hits=[],
                original_hits=hits,
                rerank_time=0.0,
                method="bm25",
                scores=[]
            )
        
        try:
            with PerformanceTimer("BM25重排序"):
                # 准备文档
                documents = [hit.content for hit in hits]
                
                # 计算平均文档长度
                doc_lens = [len(self._tokenize(doc)) for doc in documents]
                self.avg_doc_len = sum(doc_lens) / len(doc_lens) if doc_lens else 1
                
                # 计算IDF
                idf_dict = self._compute_idf(documents)
                
                # 分词查询
                query_tokens = self._tokenize(query)
                
                # 计算每个文档的BM25分数
                scores = []
                for i, doc in enumerate(documents):
                    doc_tokens = self._tokenize(doc)
                    score = self._bm25_score(query_tokens, doc_tokens, doc_lens[i], idf_dict)
                    scores.append(score)
                
                # 按分数排序
                scored_hits = list(zip(hits, scores))
                scored_hits.sort(key=lambda x: x[1], reverse=True)
                
                # 更新SearchHit的score
                reranked_hits = []
                final_scores = []
                for hit, score in scored_hits:
                    new_hit = SearchHit(
                        id=hit.id,
                        score=float(score),
                        content=hit.content,
                        metadata=hit.metadata,
                        doc_id=hit.doc_id,
                        chunk_index=hit.chunk_index
                    )
                    reranked_hits.append(new_hit)
                    final_scores.append(score)
                
                # 截取top_k
                if top_k:
                    reranked_hits = reranked_hits[:top_k]
                    final_scores = final_scores[:top_k]
                
                rerank_time = time.time() - start_time
                
                logger.info(f"BM25重排序完成: {len(reranked_hits)} 个结果, 耗时 {rerank_time:.3f}s")
                
                return RerankResult(
                    query=query,
                    reranked_hits=reranked_hits,
                    original_hits=hits,
                    rerank_time=rerank_time,
                    method="bm25",
                    scores=final_scores
                )
        
        except Exception as e:
            logger.error(f"BM25重排序失败: {str(e)}")
            return RerankResult(
                query=query,
                reranked_hits=hits,
                original_hits=hits,
                rerank_time=time.time() - start_time,
                method="bm25",
                scores=[]
            )


class EmbeddingReranker(BaseReranker):
    """嵌入重排序器 - 基于查询和文档的语义相似度"""
    
    def __init__(self, embedding_manager: EmbeddingManager):
        self.embedding_manager = embedding_manager
        logger.info("嵌入重排序器初始化完成")
    
    def rerank(self, query: str, hits: List[SearchHit], top_k: int = None) -> RerankResult:
        """使用嵌入相似度重排序"""
        start_time = time.time()
        
        if not hits:
            return RerankResult(
                query=query,
                reranked_hits=[],
                original_hits=hits,
                rerank_time=0.0,
                method="embedding",
                scores=[]
            )
        
        try:
            with PerformanceTimer("嵌入重排序"):
                # 生成查询嵌入
                query_embedding = self.embedding_manager.embed_query(query)
                
                # 生成文档嵌入
                documents = [hit.content for hit in hits]
                doc_embeddings = self.embedding_manager.embed_documents(documents)
                
                # 计算相似度分数
                similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
                
                # 按相似度排序
                scored_hits = list(zip(hits, similarities))
                scored_hits.sort(key=lambda x: x[1], reverse=True)
                
                # 更新SearchHit的score
                reranked_hits = []
                final_scores = []
                for hit, score in scored_hits:
                    new_hit = SearchHit(
                        id=hit.id,
                        score=float(score),
                        content=hit.content,
                        metadata=hit.metadata,
                        doc_id=hit.doc_id,
                        chunk_index=hit.chunk_index
                    )
                    reranked_hits.append(new_hit)
                    final_scores.append(score)
                
                # 截取top_k
                if top_k:
                    reranked_hits = reranked_hits[:top_k]
                    final_scores = final_scores[:top_k]
                
                rerank_time = time.time() - start_time
                
                logger.info(f"嵌入重排序完成: {len(reranked_hits)} 个结果, 耗时 {rerank_time:.3f}s")
                
                return RerankResult(
                    query=query,
                    reranked_hits=reranked_hits,
                    original_hits=hits,
                    rerank_time=rerank_time,
                    method="embedding",
                    scores=final_scores
                )
        
        except Exception as e:
            logger.error(f"嵌入重排序失败: {str(e)}")
            return RerankResult(
                query=query,
                reranked_hits=hits,
                original_hits=hits,
                rerank_time=time.time() - start_time,
                method="embedding",
                scores=[]
            )


class CrossEncoderReranker(BaseReranker):
    """交叉编码器重排序器 - 基于查询-文档对的相关性评分"""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        self.model_name = model_name
        self.model = None
        self._initialize_model()
        
    def _initialize_model(self):
        """初始化交叉编码器模型"""
        try:
            # 这里可以集成Hugging Face的交叉编码器模型
            # 或者使用API服务
            logger.info(f"交叉编码器重排序器初始化: {self.model_name}")
            # self.model = CrossEncoder(self.model_name)
        except Exception as e:
            logger.warning(f"交叉编码器模型初始化失败: {str(e)}")
    
    def _compute_relevance_score(self, query: str, document: str) -> float:
        """计算查询-文档相关性分数"""
        # 这里实现一个简化的相关性计算
        # 实际项目中应该使用真正的交叉编码器模型
        
        # 简单的基于关键词重叠的相关性计算
        query_tokens = set(jieba.cut(query.lower()))
        doc_tokens = set(jieba.cut(document.lower()))
        
        if not query_tokens or not doc_tokens:
            return 0.0
        
        # Jaccard相似度
        intersection = len(query_tokens & doc_tokens)
        union = len(query_tokens | doc_tokens)
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def rerank(self, query: str, hits: List[SearchHit], top_k: int = None) -> RerankResult:
        """使用交叉编码器重排序"""
        start_time = time.time()
        
        if not hits:
            return RerankResult(
                query=query,
                reranked_hits=[],
                original_hits=hits,
                rerank_time=0.0,
                method="cross_encoder",
                scores=[]
            )
        
        try:
            with PerformanceTimer("交叉编码器重排序"):
                # 计算每个文档的相关性分数
                scores = []
                for hit in hits:
                    score = self._compute_relevance_score(query, hit.content)
                    scores.append(score)
                
                # 按分数排序
                scored_hits = list(zip(hits, scores))
                scored_hits.sort(key=lambda x: x[1], reverse=True)
                
                # 更新SearchHit的score
                reranked_hits = []
                final_scores = []
                for hit, score in scored_hits:
                    new_hit = SearchHit(
                        id=hit.id,
                        score=float(score),
                        content=hit.content,
                        metadata=hit.metadata,
                        doc_id=hit.doc_id,
                        chunk_index=hit.chunk_index
                    )
                    reranked_hits.append(new_hit)
                    final_scores.append(score)
                
                # 截取top_k
                if top_k:
                    reranked_hits = reranked_hits[:top_k]
                    final_scores = final_scores[:top_k]
                
                rerank_time = time.time() - start_time
                
                logger.info(f"交叉编码器重排序完成: {len(reranked_hits)} 个结果, 耗时 {rerank_time:.3f}s")
                
                return RerankResult(
                    query=query,
                    reranked_hits=reranked_hits,
                    original_hits=hits,
                    rerank_time=rerank_time,
                    method="cross_encoder",
                    scores=final_scores
                )
        
        except Exception as e:
            logger.error(f"交叉编码器重排序失败: {str(e)}")
            return RerankResult(
                query=query,
                reranked_hits=hits,
                original_hits=hits,
                rerank_time=time.time() - start_time,
                method="cross_encoder",
                scores=[]
            )


class HybridReranker(BaseReranker):
    """混合重排序器 - 结合多种重排序策略"""
    
    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        bm25_weight: float = 0.4,
        embedding_weight: float = 0.4,
        cross_encoder_weight: float = 0.2
    ):
        self.bm25_reranker = BM25Reranker()
        self.embedding_reranker = EmbeddingReranker(embedding_manager)
        self.cross_encoder_reranker = CrossEncoderReranker()
        
        self.bm25_weight = bm25_weight
        self.embedding_weight = embedding_weight
        self.cross_encoder_weight = cross_encoder_weight
        
        # 确保权重和为1
        total_weight = bm25_weight + embedding_weight + cross_encoder_weight
        if total_weight > 0:
            self.bm25_weight /= total_weight
            self.embedding_weight /= total_weight
            self.cross_encoder_weight /= total_weight
        
        logger.info(f"混合重排序器初始化: BM25={self.bm25_weight:.2f}, 嵌入={self.embedding_weight:.2f}, 交叉编码器={self.cross_encoder_weight:.2f}")
    
    def rerank(self, query: str, hits: List[SearchHit], top_k: int = None) -> RerankResult:
        """使用混合策略重排序"""
        start_time = time.time()
        
        if not hits:
            return RerankResult(
                query=query,
                reranked_hits=[],
                original_hits=hits,
                rerank_time=0.0,
                method="hybrid",
                scores=[]
            )
        
        try:
            with PerformanceTimer("混合重排序"):
                # 获取各种重排序结果
                bm25_result = self.bm25_reranker.rerank(query, hits, top_k=None)
                embedding_result = self.embedding_reranker.rerank(query, hits, top_k=None)
                cross_encoder_result = self.cross_encoder_reranker.rerank(query, hits, top_k=None)
                
                # 创建分数映射
                bm25_scores = {hit.id: score for hit, score in zip(bm25_result.reranked_hits, bm25_result.scores)}
                embedding_scores = {hit.id: score for hit, score in zip(embedding_result.reranked_hits, embedding_result.scores)}
                cross_encoder_scores = {hit.id: score for hit, score in zip(cross_encoder_result.reranked_hits, cross_encoder_result.scores)}
                
                # 归一化分数
                def normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
                    if not scores:
                        return scores
                    min_score = min(scores.values())
                    max_score = max(scores.values())
                    if max_score == min_score:
                        return {k: 0.5 for k in scores.keys()}
                    return {k: (v - min_score) / (max_score - min_score) for k, v in scores.items()}
                
                bm25_scores = normalize_scores(bm25_scores)
                embedding_scores = normalize_scores(embedding_scores)
                cross_encoder_scores = normalize_scores(cross_encoder_scores)
                
                # 计算混合分数
                final_scores = {}
                for hit in hits:
                    hit_id = hit.id
                    bm25_score = bm25_scores.get(hit_id, 0.0)
                    embedding_score = embedding_scores.get(hit_id, 0.0)
                    cross_encoder_score = cross_encoder_scores.get(hit_id, 0.0)
                    
                    final_score = (
                        self.bm25_weight * bm25_score +
                        self.embedding_weight * embedding_score +
                        self.cross_encoder_weight * cross_encoder_score
                    )
                    final_scores[hit_id] = final_score
                
                # 按最终分数排序
                scored_hits = [(hit, final_scores[hit.id]) for hit in hits]
                scored_hits.sort(key=lambda x: x[1], reverse=True)
                
                # 更新SearchHit的score
                reranked_hits = []
                scores_list = []
                for hit, score in scored_hits:
                    new_hit = SearchHit(
                        id=hit.id,
                        score=float(score),
                        content=hit.content,
                        metadata=hit.metadata,
                        doc_id=hit.doc_id,
                        chunk_index=hit.chunk_index
                    )
                    reranked_hits.append(new_hit)
                    scores_list.append(score)
                
                # 截取top_k
                if top_k:
                    reranked_hits = reranked_hits[:top_k]
                    scores_list = scores_list[:top_k]
                
                rerank_time = time.time() - start_time
                
                logger.info(f"混合重排序完成: {len(reranked_hits)} 个结果, 耗时 {rerank_time:.3f}s")
                
                return RerankResult(
                    query=query,
                    reranked_hits=reranked_hits,
                    original_hits=hits,
                    rerank_time=rerank_time,
                    method="hybrid",
                    scores=scores_list
                )
        
        except Exception as e:
            logger.error(f"混合重排序失败: {str(e)}")
            return RerankResult(
                query=query,
                reranked_hits=hits,
                original_hits=hits,
                rerank_time=time.time() - start_time,
                method="hybrid",
                scores=[]
            )