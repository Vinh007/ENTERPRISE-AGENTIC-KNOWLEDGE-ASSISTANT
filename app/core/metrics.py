"""
==============================================================================
TỆP TIN: app/core/metrics.py
MỤC ĐÍCH: Bộ thu thập và đo lường chỉ số vận hành thời gian thực (Observability & Metrics Collector).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. Ghi nhận thời gian phản hồi (latency) của từng yêu cầu truy vấn (Query Latency).
2. Đo lường Time-To-First-Token (TTFT) khi người dùng yêu cầu truyền tải trực tiếp (SSE Streaming).
3. Tính toán các chỉ số phân vị hiệu năng: P50 (trung vị), P95, P99 theo chuẩn Production.
4. Theo dõi tần suất gọi và mức độ sử dụng của từng công cụ trong bộ 6 Tools của Agent.
5. Đếm tổng số yêu cầu thành công, số lỗi, và thời gian hoạt động của hệ thống (Uptime).
6. Đảm bảo an toàn đa luồng (Thread-safe) hoàn toàn trên bộ nhớ RAM.
==============================================================================
"""

import time
import threading
from typing import Dict, List, Any, Optional
import numpy as np


class MetricsCollector:
    """
    Lớp Singleton quản lý chỉ số giám sát vận hành thời gian thực của hệ thống.
    Lưu trữ trên RAM và tự động reset khi khởi động lại ứng dụng.
    """

    _instance: Optional["MetricsCollector"] = None
    _lock = threading.Lock()

    def __init__(self):
        self.start_time = time.time()
        self.total_requests: int = 0
        self.successful_requests: int = 0
        self.failed_requests: int = 0
        self.latencies_ms: List[float] = []
        self.ttft_ms: List[float] = []
        self.tool_usage_counts: Dict[str, int] = {}
        self.retrieval_latencies_ms: List[float] = []
        self.llm_latencies_ms: List[float] = []

    @classmethod
    def get_instance(cls) -> "MetricsCollector":
        """Lấy đối tượng duy nhất (Thread-safe Singleton)."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = MetricsCollector()
            return cls._instance

    def record_query(
        self,
        latency_ms: float,
        success: bool = True,
        ttft_ms: Optional[float] = None,
        retrieval_ms: Optional[float] = None,
        llm_ms: Optional[float] = None,
        tools_used: Optional[List[str]] = None
    ) -> None:
        """
        Ghi nhận thông tin hiệu năng sau khi một yêu cầu chat kết thúc.
        """
        with self._lock:
            self.total_requests += 1
            if success:
                self.successful_requests += 1
            else:
                self.failed_requests += 1

            self.latencies_ms.append(latency_ms)
            # Giữ tối đa 2000 mẫu gần nhất để tiết kiệm RAM
            if len(self.latencies_ms) > 2000:
                self.latencies_ms.pop(0)

            if ttft_ms is not None:
                self.ttft_ms.append(ttft_ms)
                if len(self.ttft_ms) > 2000:
                    self.ttft_ms.pop(0)

            if retrieval_ms is not None:
                self.retrieval_latencies_ms.append(retrieval_ms)
                if len(self.retrieval_latencies_ms) > 2000:
                    self.retrieval_latencies_ms.pop(0)

            if llm_ms is not None:
                self.llm_latencies_ms.append(llm_ms)
                if len(self.llm_latencies_ms) > 2000:
                    self.llm_latencies_ms.pop(0)

            if tools_used:
                for tool in tools_used:
                    self.tool_usage_counts[tool] = self.tool_usage_counts.get(tool, 0) + 1

    def get_metrics_summary(self) -> Dict[str, Any]:
        """
        Tổng hợp các chỉ số hiệu năng phân vị P50, P95, TTFT và trạng thái hệ thống.
        """
        with self._lock:
            uptime_seconds = time.time() - self.start_time
            
            p50 = float(np.percentile(self.latencies_ms, 50)) if self.latencies_ms else 0.0
            p95 = float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0
            p99 = float(np.percentile(self.latencies_ms, 99)) if self.latencies_ms else 0.0
            avg_latency = float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0

            avg_ttft = float(np.mean(self.ttft_ms)) if self.ttft_ms else 0.0
            p50_ttft = float(np.percentile(self.ttft_ms, 50)) if self.ttft_ms else 0.0

            avg_retrieval = float(np.mean(self.retrieval_latencies_ms)) if self.retrieval_latencies_ms else 0.0
            avg_llm = float(np.mean(self.llm_latencies_ms)) if self.llm_latencies_ms else 0.0

            return {
                "uptime_seconds": round(uptime_seconds, 1),
                "uptime_human": f"{int(uptime_seconds // 3600)}h {int((uptime_seconds % 3600) // 60)}m {int(uptime_seconds % 60)}s",
                "total_requests": self.total_requests,
                "successful_requests": self.successful_requests,
                "failed_requests": self.failed_requests,
                "success_rate_pct": round((self.successful_requests / self.total_requests * 100.0), 2) if self.total_requests else 100.0,
                "latency_metrics": {
                    "avg_ms": round(avg_latency, 2),
                    "p50_ms": round(p50, 2),
                    "p95_ms": round(p95, 2),
                    "p99_ms": round(p99, 2),
                },
                "streaming_metrics": {
                    "avg_ttft_ms": round(avg_ttft, 2),
                    "p50_ttft_ms": round(p50_ttft, 2)
                },
                "breakdown_latency": {
                    "avg_retrieval_ms": round(avg_retrieval, 2),
                    "avg_llm_ms": round(avg_llm, 2)
                },
                "tool_usage_counts": dict(sorted(self.tool_usage_counts.items(), key=lambda x: x[1], reverse=True))
            }

