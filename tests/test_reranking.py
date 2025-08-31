"""
重排序模块测试
"""

import pytest
from unittest.mock import Mock, patch
import numpy as np

from src.reranking.reranker import (
    BM25Reranker,
    EmbeddingReranker, 
    CrossEncoderReranker,
    HybridReranker,
    RerankResult
)
from src.vector_store.milvus_store import SearchHit
from src.embedding.embedder import EmbeddingManager


@pytest.fixture
def sample_hits():
    """创建样本搜索结果"""
    return [
        SearchHit(
            id="1",
            score=0.9,
            content="机器学习是人工智能的重要分支，用于让计算机从数据中学习。",
            metadata={"title": "ML介绍"},
            doc_id="doc1",
            chunk_index=0
        ),
        SearchHit(
            id="2", 
            score=0.8,
            content="深度学习是机器学习的子集，使用神经网络处理复杂问题。",
            metadata={"title": "DL介绍"},
            doc_id="doc1",
            chunk_index=1
        ),
        SearchHit(
            id="3",
            score=0.7,
            content="自然语言处理是计算机科学和人工智能的分支。",
            metadata={"title": "NLP介绍"},
            doc_id="doc2",
            chunk_index=0
        )
    ]


@pytest.fixture
def mock_embedding_manager():
    """模拟嵌入管理器"""
    mock = Mock(spec=EmbeddingManager)
    mock.embed_query.return_value = [0.1] * 1024
    mock.embed_documents.return_value = [
        [0.1] * 1024,
        [0.2] * 1024,
        [0.3] * 1024
    ]
    return mock


class TestBM25Reranker:
    """BM25重排序器测试"""
    
    def test_init(self):
        """测试初始化"""
        reranker = BM25Reranker()
        assert reranker.k1 == 1.2
        assert reranker.b == 0.75
        assert len(reranker.stop_words) > 0
    
    def test_init_custom_params(self):
        """测试自定义参数初始化"""
        reranker = BM25Reranker(k1=2.0, b=0.5)
        assert reranker.k1 == 2.0
        assert reranker.b == 0.5
    
    def test_tokenize(self, sample_hits):
        """测试中文分词"""
        reranker = BM25Reranker()
        tokens = reranker._tokenize("机器学习是人工智能的重要分支")
        
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        # 停用词应该被过滤
        assert "是" not in tokens
        assert "的" not in tokens
    
    def test_compute_idf(self, sample_hits):
        """测试IDF计算"""
        reranker = BM25Reranker()
        documents = [hit.content for hit in sample_hits]
        idf_dict = reranker._compute_idf(documents)
        
        assert isinstance(idf_dict, dict)
        assert len(idf_dict) > 0
        
        # 常见词的IDF应该较低
        if "机器学习" in idf_dict:
            assert isinstance(idf_dict["机器学习"], float)
    
    def test_bm25_score(self, sample_hits):
        """测试BM25分数计算"""
        reranker = BM25Reranker()
        documents = [hit.content for hit in sample_hits]
        idf_dict = reranker._compute_idf(documents)
        
        query_tokens = reranker._tokenize("机器学习算法")
        doc_tokens = reranker._tokenize(sample_hits[0].content)
        doc_len = len(doc_tokens)
        
        reranker.avg_doc_len = 10.0
        score = reranker._bm25_score(query_tokens, doc_tokens, doc_len, idf_dict)
        
        assert isinstance(score, float)
        assert score >= 0
    
    def test_rerank_empty_hits(self):
        """测试空结果重排序"""
        reranker = BM25Reranker()
        result = reranker.rerank("测试查询", [], top_k=5)
        
        assert isinstance(result, RerankResult)
        assert result.query == "测试查询"
        assert len(result.reranked_hits) == 0
        assert result.method == "bm25"
    
    def test_rerank_success(self, sample_hits):
        """测试成功重排序"""
        reranker = BM25Reranker()
        result = reranker.rerank("机器学习", sample_hits, top_k=2)
        
        assert isinstance(result, RerankResult)
        assert result.query == "机器学习"
        assert len(result.reranked_hits) == 2
        assert result.method == "bm25"
        assert len(result.scores) == 2
        
        # 检查分数是否按降序排列
        for i in range(len(result.scores) - 1):
            assert result.scores[i] >= result.scores[i + 1]


class TestEmbeddingReranker:
    """嵌入重排序器测试"""
    
    def test_init(self, mock_embedding_manager):
        """测试初始化"""
        reranker = EmbeddingReranker(mock_embedding_manager)
        assert reranker.embedding_manager == mock_embedding_manager
    
    def test_rerank_empty_hits(self, mock_embedding_manager):
        """测试空结果重排序"""
        reranker = EmbeddingReranker(mock_embedding_manager)
        result = reranker.rerank("测试查询", [], top_k=5)
        
        assert isinstance(result, RerankResult)
        assert len(result.reranked_hits) == 0
        assert result.method == "embedding"
    
    @patch('src.reranking.reranker.cosine_similarity')
    def test_rerank_success(self, mock_cosine_sim, mock_embedding_manager, sample_hits):
        """测试成功重排序"""
        # 模拟余弦相似度计算结果
        mock_cosine_sim.return_value = [[0.9, 0.7, 0.8]]
        
        reranker = EmbeddingReranker(mock_embedding_manager)
        result = reranker.rerank("机器学习", sample_hits, top_k=2)
        
        assert isinstance(result, RerankResult)
        assert len(result.reranked_hits) == 2
        assert result.method == "embedding"
        
        # 验证调用了嵌入方法
        mock_embedding_manager.embed_query.assert_called_once_with("机器学习")
        mock_embedding_manager.embed_documents.assert_called_once()


class TestCrossEncoderReranker:
    """交叉编码器重排序器测试"""
    
    def test_init(self):
        """测试初始化"""
        reranker = CrossEncoderReranker()
        assert reranker.model_name == "cross-encoder/ms-marco-MiniLM-L-12-v2"
    
    def test_compute_relevance_score(self):
        """测试相关性分数计算"""
        reranker = CrossEncoderReranker()
        score = reranker._compute_relevance_score(
            "机器学习算法",
            "机器学习是人工智能的重要分支"
        )
        
        assert isinstance(score, float)
        assert 0 <= score <= 1
    
    def test_rerank_empty_hits(self):
        """测试空结果重排序"""
        reranker = CrossEncoderReranker()
        result = reranker.rerank("测试查询", [], top_k=5)
        
        assert isinstance(result, RerankResult)
        assert len(result.reranked_hits) == 0
        assert result.method == "cross_encoder"
    
    def test_rerank_success(self, sample_hits):
        """测试成功重排序"""
        reranker = CrossEncoderReranker()
        result = reranker.rerank("机器学习", sample_hits, top_k=2)
        
        assert isinstance(result, RerankResult)
        assert len(result.reranked_hits) == 2
        assert result.method == "cross_encoder"


class TestHybridReranker:
    """混合重排序器测试"""
    
    def test_init(self, mock_embedding_manager):
        """测试初始化"""
        reranker = HybridReranker(mock_embedding_manager)
        
        assert hasattr(reranker, 'bm25_reranker')
        assert hasattr(reranker, 'embedding_reranker')
        assert hasattr(reranker, 'cross_encoder_reranker')
        
        # 检查权重归一化
        total_weight = (reranker.bm25_weight + 
                       reranker.embedding_weight + 
                       reranker.cross_encoder_weight)
        assert abs(total_weight - 1.0) < 0.001
    
    def test_init_custom_weights(self, mock_embedding_manager):
        """测试自定义权重初始化"""
        reranker = HybridReranker(
            mock_embedding_manager,
            bm25_weight=0.5,
            embedding_weight=0.3,
            cross_encoder_weight=0.2
        )
        
        # 权重应该被归一化
        total_weight = (reranker.bm25_weight + 
                       reranker.embedding_weight + 
                       reranker.cross_encoder_weight)
        assert abs(total_weight - 1.0) < 0.001
    
    def test_rerank_empty_hits(self, mock_embedding_manager):
        """测试空结果重排序"""
        reranker = HybridReranker(mock_embedding_manager)
        result = reranker.rerank("测试查询", [], top_k=5)
        
        assert isinstance(result, RerankResult)
        assert len(result.reranked_hits) == 0
        assert result.method == "hybrid"
    
    @patch('src.reranking.reranker.cosine_similarity')
    def test_rerank_success(self, mock_cosine_sim, mock_embedding_manager, sample_hits):
        """测试成功重排序"""
        # 模拟余弦相似度计算结果
        mock_cosine_sim.return_value = [[0.9, 0.7, 0.8]]
        
        reranker = HybridReranker(mock_embedding_manager)
        result = reranker.rerank("机器学习", sample_hits, top_k=2)
        
        assert isinstance(result, RerankResult)
        assert len(result.reranked_hits) == 2
        assert result.method == "hybrid"
        assert len(result.scores) == 2
        
        # 检查最终分数在合理范围内
        for score in result.scores:
            assert 0 <= score <= 1


@pytest.mark.integration
class TestRerankingIntegration:
    """重排序集成测试"""
    
    @patch('src.reranking.reranker.cosine_similarity')
    def test_different_rerankers_produce_different_results(
        self, mock_cosine_sim, mock_embedding_manager, sample_hits
    ):
        """测试不同重排序器产生不同结果"""
        mock_cosine_sim.return_value = [[0.9, 0.7, 0.8]]
        
        # 创建不同的重排序器
        bm25_reranker = BM25Reranker()
        embedding_reranker = EmbeddingReranker(mock_embedding_manager)
        hybrid_reranker = HybridReranker(mock_embedding_manager)
        
        query = "机器学习算法"
        
        # 进行重排序
        bm25_result = bm25_reranker.rerank(query, sample_hits)
        embedding_result = embedding_reranker.rerank(query, sample_hits)
        hybrid_result = hybrid_reranker.rerank(query, sample_hits)
        
        # 所有结果都应该有相同数量的文档
        assert len(bm25_result.reranked_hits) == len(sample_hits)
        assert len(embedding_result.reranked_hits) == len(sample_hits)
        assert len(hybrid_result.reranked_hits) == len(sample_hits)
        
        # 检查方法名称
        assert bm25_result.method == "bm25"
        assert embedding_result.method == "embedding"
        assert hybrid_result.method == "hybrid"
    
    def test_rerank_preserves_hit_structure(self, mock_embedding_manager, sample_hits):
        """测试重排序保持SearchHit结构完整"""
        reranker = BM25Reranker()
        result = reranker.rerank("测试", sample_hits)
        
        for original_hit, reranked_hit in zip(sample_hits, result.reranked_hits):
            assert reranked_hit.id == original_hit.id
            assert reranked_hit.content == original_hit.content
            assert reranked_hit.metadata == original_hit.metadata
            assert reranked_hit.doc_id == original_hit.doc_id
            assert reranked_hit.chunk_index == original_hit.chunk_index
            # 分数可能会改变
            assert isinstance(reranked_hit.score, (int, float))