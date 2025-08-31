from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
import jieba
import jieba.analyse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
from collections import Counter

from loguru import logger

from src.vector_store.milvus_store import MilvusVectorStore, SearchHit
from src.embedding.embedder import EmbeddingManager
from src.utils.helpers import get_config, PerformanceTimer
from src.reranking.reranker import HybridReranker, BM25Reranker, EmbeddingReranker, RerankResult


@dataclass
class RetrievalResult:
    """检索结果数据结构"""
    query: str
    hits: List[SearchHit]
    dense_hits: List[SearchHit]
    sparse_hits: List[SearchHit]
    total_hits: int
    retrieval_time: float
    method: str = "hybrid"
    rerank_result: Optional[RerankResult] = None


@dataclass
class KeywordMatch:
    """关键词匹配结果"""
    chunk_id: str
    score: float
    matched_keywords: List[str]
    content: str
    metadata: Dict[str, Any]


class KeywordExtractor:
    """关键词提取器"""
    
    def __init__(self):
        # 设置jieba分词
        jieba.setLogLevel('WARNING')  # 减少jieba日志输出
        
        # 停用词列表
        self.stop_words = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都',
            '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你',
            '会', '着', '没有', '看', '好', '自己', '这', '那', '它', '他',
            '她', '我们', '你们', '他们', '什么', '怎么', '为什么', '哪里',
            '什么时候', '怎样', '多少', '几', '第一', '第二'
        }
        
        logger.info("关键词提取器初始化完成")
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """提取关键词"""
        try:
            # 使用TF-IDF提取关键词
            keywords = jieba.analyse.extract_tags(
                text,
                topK=top_k,
                withWeight=False,
                allowPOS=('n', 'nz', 'v', 'vd', 'vn', 'l', 'a', 'd')
            )
            
            # 过滤停用词和短词
            filtered_keywords = [
                kw for kw in keywords 
                if kw not in self.stop_words and len(kw) > 1
            ]
            
            return filtered_keywords[:top_k]
            
        except Exception as e:
            logger.warning(f"关键词提取失败: {str(e)}")
            return []
    
    def extract_entities(self, text: str) -> List[str]:
        """提取命名实体（简化版）"""
        try:
            # 使用正则表达式提取一些常见实体
            entities = []
            
            # 提取数字
            numbers = re.findall(r'\d+(?:\.\d+)?', text)
            entities.extend(numbers)
            
            # 提取英文单词
            english_words = re.findall(r'[A-Za-z]+', text)
            entities.extend([w for w in english_words if len(w) > 2])
            
            return list(set(entities))
            
        except Exception as e:
            logger.warning(f"实体提取失败: {str(e)}")
            return []


class SparseRetriever:
    """稀疏检索器（基于关键词和TF-IDF）"""
    
    def __init__(self):
        self.keyword_extractor = KeywordExtractor()
        self.vectorizer = None
        self.document_vectors = None
        self.document_metadata = []
        
        logger.info("稀疏检索器初始化完成")
    
    def build_index(self, documents: List[SearchHit]):
        """构建TF-IDF索引"""
        try:
            with PerformanceTimer("构建TF-IDF索引"):
                # 准备文档文本
                texts = [hit.content for hit in documents]
                
                # 自定义分词器
                def chinese_tokenizer(text):
                    return list(jieba.cut(text, cut_all=False))
                
                # 构建TF-IDF向量化器
                self.vectorizer = TfidfVectorizer(
                    tokenizer=chinese_tokenizer,
                    stop_words=list(self.keyword_extractor.stop_words),
                    max_features=10000,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95
                )
                
                # 训练并转换文档
                self.document_vectors = self.vectorizer.fit_transform(texts)
                
                # 存储文档元数据
                self.document_metadata = documents
                
                logger.info(f"TF-IDF索引构建完成: {len(documents)} 个文档, {self.document_vectors.shape[1]} 个特征")
        
        except Exception as e:
            logger.error(f"构建TF-IDF索引失败: {str(e)}")
            raise
    
    def search(self, query: str, top_k: int = 10) -> List[SearchHit]:
        """基于TF-IDF的稀疏检索"""
        if self.vectorizer is None or self.document_vectors is None:
            logger.warning("TF-IDF索引未构建，返回空结果")
            return []
        
        try:
            with PerformanceTimer("TF-IDF检索"):
                # 将查询转换为向量
                query_vector = self.vectorizer.transform([query])
                
                # 计算相似度
                similarities = cosine_similarity(query_vector, self.document_vectors).flatten()
                
                # 获取top-k结果，按相似度降序排序
                top_indices = np.argsort(similarities)[::-1][:top_k]
                
                # 构建结果，返回所有结果（包括负分数，BM25可能为负）
                results = []
                for idx in top_indices:
                    hit = self.document_metadata[idx]
                    # 创建新的SearchHit，更新score
                    result_hit = SearchHit(
                        id=hit.id,
                        score=float(similarities[idx]),
                        content=hit.content,
                        metadata=hit.metadata,
                        doc_id=hit.doc_id,
                        chunk_index=hit.chunk_index
                    )
                    results.append(result_hit)
                
                logger.debug(f"TF-IDF检索完成: 返回 {len(results)} 个结果")
                return results
        
        except Exception as e:
            logger.error(f"TF-IDF检索失败: {str(e)}")
            return []
    
    def keyword_search(self, query: str, documents: List[SearchHit], top_k: int = 10) -> List[SearchHit]:
        """基于关键词的简单检索"""
        try:
            # 提取查询关键词
            query_keywords = self.keyword_extractor.extract_keywords(query, top_k=20)
            if not query_keywords:
                return []
            
            # 计算每个文档的关键词匹配分数
            matches = []
            
            for hit in documents:
                doc_keywords = self.keyword_extractor.extract_keywords(hit.content, top_k=30)
                
                # 计算关键词重叠
                matched_keywords = set(query_keywords) & set(doc_keywords)
                
                if matched_keywords:
                    # 计算匹配分数（基于匹配关键词数量和权重）
                    score = 0.0
                    for keyword in matched_keywords:
                        # 关键词在查询中的位置权重
                        query_weight = 1.0 / (query_keywords.index(keyword) + 1) if keyword in query_keywords else 0
                        # 关键词在文档中的位置权重
                        doc_weight = 1.0 / (doc_keywords.index(keyword) + 1) if keyword in doc_keywords else 0
                        score += query_weight * doc_weight
                    
                    # 归一化分数
                    score = score / len(query_keywords)
                    
                    # 创建新的SearchHit
                    result_hit = SearchHit(
                        id=hit.id,
                        score=score,
                        content=hit.content,
                        metadata=hit.metadata,
                        doc_id=hit.doc_id,
                        chunk_index=hit.chunk_index
                    )
                    matches.append(result_hit)
            
            # 按分数排序并返回top-k
            matches.sort(key=lambda x: x.score, reverse=True)
            return matches[:top_k]
        
        except Exception as e:
            logger.error(f"关键词检索失败: {str(e)}")
            return []


class HybridRetriever:
    """混合检索器 - 结合稠密向量和稀疏检索"""
    
    def __init__(
        self,
        vector_store: MilvusVectorStore,
        embedding_manager: EmbeddingManager,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        similarity_threshold: Optional[float] = None,
        enable_rerank: bool = True,
        rerank_method: str = "hybrid"
    ):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.dense_weight = dense_weight or get_config("retrieval.dense_weight", 0.7)
        self.sparse_weight = sparse_weight or get_config("retrieval.sparse_weight", 0.3)
        self.similarity_threshold = similarity_threshold or get_config("retrieval.similarity_threshold", 0.7)
        self.enable_rerank = enable_rerank or get_config("retrieval.rerank", True)
        self.rerank_method = rerank_method or get_config("retrieval.rerank_method", "hybrid")
        
        self.sparse_retriever = SparseRetriever()
        self.is_sparse_index_built = False
        
        # 初始化重排序器
        if self.enable_rerank:
            if self.rerank_method == "bm25":
                self.reranker = BM25Reranker()
            elif self.rerank_method == "embedding":
                self.reranker = EmbeddingReranker(embedding_manager)
            elif self.rerank_method == "hybrid":
                self.reranker = HybridReranker(embedding_manager)
            else:
                logger.warning(f"未知的重排序方法: {self.rerank_method}，使用BM25")
                self.reranker = BM25Reranker()
        else:
            self.reranker = None
        
        logger.info(f"混合检索器初始化: dense_weight={self.dense_weight}, sparse_weight={self.sparse_weight}, rerank={self.enable_rerank}, rerank_method={self.rerank_method}")
    
    def build_sparse_index(self, force_rebuild: bool = False):
        """构建稀疏检索索引"""
        if self.is_sparse_index_built and not force_rebuild:
            logger.info("稀疏检索索引已存在，跳过构建")
            return
        
        try:
            # 从向量数据库获取所有文档 - 使用正确的query方法
            logger.info("从向量数据库获取文档以构建稀疏索引...")
            
            if not self.vector_store.collection:
                logger.error("向量存储集合未初始化")
                return
            
            # 使用query()而不是search()来获取所有文档
            all_results = self.vector_store.collection.query(
                expr="doc_id != ''",  # 获取所有有doc_id的记录
                output_fields=["id", "content", "doc_id", "chunk_index", "metadata"],
                limit=16384  # Milvus默认最大限制
            )
            
            if not all_results:
                logger.warning("没有找到文档来构建稀疏索引")
                return
            
            # 转换为SearchHit格式
            all_hits = []
            for result in all_results:
                try:
                    import json
                    metadata = json.loads(result.get('metadata', '{}'))
                    
                    hit = SearchHit(
                        id=str(result.get('id', '')),
                        score=1.0,  # query结果没有score，设为1.0
                        content=result.get('content', ''),
                        metadata=metadata,
                        doc_id=result.get('doc_id', ''),
                        chunk_index=int(result.get('chunk_index', 0))
                    )
                    all_hits.append(hit)
                except Exception as parse_e:
                    logger.warning(f"解析文档结果失败: {str(parse_e)}")
                    continue
            
            if not all_hits:
                logger.warning("没有有效文档用于构建稀疏索引")
                return
            
            # 构建TF-IDF索引
            self.sparse_retriever.build_index(all_hits)
            self.is_sparse_index_built = True
            
            logger.info(f"稀疏检索索引构建完成，包含 {len(all_hits)} 个文档")
        
        except Exception as e:
            logger.error(f"构建稀疏检索索引失败: {str(e)}")
    
    def dense_search(self, query: str, top_k: int = 10) -> List[SearchHit]:
        """稠密向量检索"""
        try:
            with PerformanceTimer("稠密向量检索"):
                # 生成查询嵌入
                query_embedding = self.embedding_manager.embed_query(query)
                
                # 向量检索 - 直接获取足够的结果，不预先过滤
                hits = self.vector_store.search(
                    query_embedding=query_embedding,
                    top_k=top_k,  # 直接获取所需数量
                    filter_expr=None
                )
                
                # 只保留高于阈值的结果
                filtered_hits = [
                    hit for hit in hits 
                    if hit.score >= self.similarity_threshold
                ]
                
                logger.debug(f"稠密检索完成: {len(filtered_hits)} 个有效结果")
                return filtered_hits
        
        except Exception as e:
            logger.error(f"稠密向量检索失败: {str(e)}")
            return []
    
    def sparse_search(self, query: str, top_k: int = 10) -> List[SearchHit]:
        """稀疏检索"""
        try:
            with PerformanceTimer("稀疏检索"):
                if not self.is_sparse_index_built:
                    logger.warning("稀疏索引未构建，尝试构建...")
                    self.build_sparse_index()
                
                if not self.is_sparse_index_built:
                    logger.warning("稀疏索引构建失败，返回空结果")
                    return []
                
                # 使用TF-IDF检索
                hits = self.sparse_retriever.search(query, top_k=top_k)
                
                logger.debug(f"稀疏检索完成: 返回 {len(hits)} 个结果")
                return hits
        
        except Exception as e:
            logger.error(f"稀疏检索失败: {str(e)}")
            return []
    
    def hybrid_search(self, query: str, top_k: int = 5) -> RetrievalResult:
        """混合检索 - 结合稠密和稀疏检索"""
        import time
        start_time = time.time()
        
        try:
            logger.info(f"开始混合检索: query='{query}', top_k={top_k}")
            
            # 分别进行稠密和稀疏检索
            # 如果启用重排序，检索更多候选结果
            search_multiplier = 3 if self.enable_rerank else 2
            dense_hits = self.dense_search(query, top_k=top_k * search_multiplier)
            sparse_hits = self.sparse_search(query, top_k=top_k * search_multiplier)
            
            # 融合结果
            if self.enable_rerank:
                # 获取更多候选结果用于重排序
                fused_hits = self._fuse_results(dense_hits, sparse_hits, top_k * 2)
            else:
                fused_hits = self._fuse_results(dense_hits, sparse_hits, top_k)
            
            rerank_result = None
            final_hits = fused_hits
            
            # 重排序
            if self.enable_rerank and self.reranker and fused_hits:
                try:
                    logger.info(f"开始重排序: 候选结果={len(fused_hits)}")
                    rerank_result = self.reranker.rerank(query, fused_hits, top_k=top_k)
                    final_hits = rerank_result.reranked_hits
                    logger.info(f"重排序完成: 最终结果={len(final_hits)}")
                except Exception as e:
                    logger.warning(f"重排序失败，使用原始结果: {str(e)}")
                    final_hits = fused_hits[:top_k]
            
            retrieval_time = time.time() - start_time
            
            result = RetrievalResult(
                query=query,
                hits=final_hits,
                dense_hits=dense_hits,
                sparse_hits=sparse_hits,
                total_hits=len(final_hits),
                retrieval_time=retrieval_time,
                method="hybrid",
                rerank_result=rerank_result
            )
            
            logger.info(f"混合检索完成: 稠密={len(dense_hits)}, 稀疏={len(sparse_hits)}, 融合={len(fused_hits)}, 最终={len(final_hits)}, 耗时={retrieval_time:.2f}s")
            return result
        
        except Exception as e:
            logger.error(f"混合检索失败: {str(e)}")
            return RetrievalResult(
                query=query,
                hits=[],
                dense_hits=[],
                sparse_hits=[],
                total_hits=0,
                retrieval_time=time.time() - start_time,
                method="hybrid"
            )
    
    def _fuse_results(self, dense_hits: List[SearchHit], sparse_hits: List[SearchHit], top_k: int) -> List[SearchHit]:
        """融合稠密和稀疏检索结果"""
        try:
            # 使用RRF (Reciprocal Rank Fusion) 算法
            score_map = {}
            
            # 处理稠密检索结果
            for rank, hit in enumerate(dense_hits):
                if hit.id not in score_map:
                    score_map[hit.id] = {
                        'hit': hit,
                        'dense_score': 0.0,
                        'sparse_score': 0.0,
                        'dense_rank': float('inf'),
                        'sparse_rank': float('inf')
                    }
                
                score_map[hit.id]['dense_score'] = hit.score
                score_map[hit.id]['dense_rank'] = rank + 1
            
            # 处理稀疏检索结果
            for rank, hit in enumerate(sparse_hits):
                if hit.id not in score_map:
                    score_map[hit.id] = {
                        'hit': hit,
                        'dense_score': 0.0,
                        'sparse_score': 0.0,
                        'dense_rank': float('inf'),
                        'sparse_rank': float('inf')
                    }
                
                score_map[hit.id]['sparse_score'] = hit.score
                score_map[hit.id]['sparse_rank'] = rank + 1
            
            # 计算融合分数
            fused_results = []
            for item_id, data in score_map.items():
                # 使用归一化分数融合
                dense_score = data['dense_score'] if data['dense_score'] != 0.0 else 0.0
                sparse_score = data['sparse_score'] if data['sparse_score'] != 0.0 else 0.0
                
                # 融合分数，保持原始分数范围
                fused_score = (self.dense_weight * dense_score) + (self.sparse_weight * sparse_score)
                
                # 创建新的SearchHit，使用融合分数
                fused_hit = SearchHit(
                    id=data['hit'].id,
                    score=fused_score,
                    content=data['hit'].content,
                    metadata=data['hit'].metadata,
                    doc_id=data['hit'].doc_id,
                    chunk_index=data['hit'].chunk_index
                )
                
                fused_results.append(fused_hit)
            
            # 按融合分数排序
            fused_results.sort(key=lambda x: x.score, reverse=True)
            
            return fused_results[:top_k]
        
        except Exception as e:
            logger.error(f"结果融合失败: {str(e)}")
            # 降级处理：如果融合失败，返回稠密检索结果
            return dense_hits[:top_k]
    
    def search(self, query: str, top_k: int = 5, method: str = "hybrid") -> RetrievalResult:
        """统一检索接口"""
        if method == "dense":
            hits = self.dense_search(query, top_k)
            return RetrievalResult(
                query=query,
                hits=hits,
                dense_hits=hits,
                sparse_hits=[],
                total_hits=len(hits),
                retrieval_time=0.0,
                method="dense"
            )
        elif method == "sparse":
            hits = self.sparse_search(query, top_k)
            return RetrievalResult(
                query=query,
                hits=hits,
                dense_hits=[],
                sparse_hits=hits,
                total_hits=len(hits),
                retrieval_time=0.0,
                method="sparse"
            )
        else:
            return self.hybrid_search(query, top_k)
    
    def update_weights(self, dense_weight: float, sparse_weight: float):
        """更新检索权重"""
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        logger.info(f"检索权重已更新: dense={dense_weight}, sparse={sparse_weight}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取检索器统计信息"""
        return {
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
            "similarity_threshold": self.similarity_threshold,
            "sparse_index_built": self.is_sparse_index_built,
            "embedding_dimension": self.embedding_manager.dimension
        }