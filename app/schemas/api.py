"""
==============================================================================
TỆP TIN: app/schemas/api.py
MỤC ĐÍCH: Định nghĩa cấu trúc dữ liệu đầu vào và đầu ra cho tầng API RESTful (Pydantic Models).
------------------------------------------------------------------------------
CHỨC NĂNG CHÍNH:
1. `ChatRequest`: Tham số yêu cầu hội thoại (câu hỏi, session_id, bộ lọc dự án, cờ streaming).
2. `ChatResponse`: Cấu trúc phản hồi JSON hoàn chỉnh (câu trả lời, Top 3 nguồn trích dẫn, nhật ký ReAct trace).
3. `DocumentItem` & `DocumentListResponse`: Thông tin thống kê chi tiết các tệp tài liệu trong kho.
4. `HealthResponse`: Trạng thái kết nối cơ sở dữ liệu Vector và mô hình LLM.
5. `MetricsResponse`: Thống kê độ trễ P50/P95, TTFT, và tần suất sử dụng công cụ.
==============================================================================
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Mô hình dữ liệu gửi lên cho yêu cầu chat."""
    message: str = Field(..., description="Câu hỏi hoặc yêu cầu từ người dùng", min_length=1)
    session_id: Optional[str] = Field(None, description="Mã định danh phiên hội thoại (RAM Session)")
    project: Optional[str] = Field(None, description="Bộ lọc định danh dự án mục tiêu")
    file_name: Optional[str] = Field(None, description="Bộ lọc tên tệp tài liệu cụ thể")
    stream: bool = Field(False, description="Bật chế độ phát dòng dữ liệu thời gian thực (SSE Streaming)")


class SourceCitation(BaseModel):
    """Mô hình đại diện cho một nguồn tài liệu trích dẫn trong Top 3."""
    rank: int = Field(..., description="Thứ tự ưu tiên sau xếp hạng tinh (1, 2, 3)")
    file_name: str = Field(..., description="Tên tệp tài liệu nguồn")
    file_type: str = Field(..., description="Loại tệp (pdf, docx, md, txt)")
    project: str = Field(..., description="Dự án trực thuộc")
    location: str = Field(..., description="Vị trí trích dẫn (Trang hoặc Tiêu đề mục)")
    confidence: float = Field(..., description="Điểm tin cậy Sigmoid từ Cross-Encoder [0, 1]")
    confidence_pct: str = Field(..., description="Độ tin cậy theo phần trăm")
    anchor_quote: str = Field(..., description="Câu neo trích dẫn chuẩn 10-12 từ dùng Ctrl+F")
    source_tag: str = Field(..., description="Thẻ nguồn dạng [Source X: File (Location)]")


class ChatResponse(BaseModel):
    """Mô hình phản hồi JSON chuẩn cho yêu cầu chat (stream=False)."""
    response: str = Field(..., description="Nội dung câu trả lời cuối cùng đã được kiểm chứng")
    session_id: str = Field(..., description="Mã định danh phiên hội thoại")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Top 3 nguồn tài liệu liên quan nhất")
    trace_logs: List[Dict[str, Any]] = Field(default_factory=list, description="Nhật ký suy luận 6 trường của ReAct Agent")
    iterations: int = Field(1, description="Số bước lặp mà Agent đã thực hiện")
    total_latency_ms: float = Field(0.0, description="Tổng thời gian thực thi (mili-giây)")


class DocumentItem(BaseModel):
    """Thông tin chi tiết của một tệp tài liệu trong kho lưu trữ `tailieu/`."""
    file_name: str = Field(..., description="Tên tệp")
    file_type: str = Field(..., description="Phần mở rộng tệp")
    size_bytes: int = Field(..., description="Kích thước tệp tính theo byte")
    size_human: str = Field(..., description="Kích thước tệp định dạng dễ đọc (KB, MB)")
    chunk_count: int = Field(0, description="Số lượng đoạn con (Child Chunks) đã trích xuất")
    modified_at: str = Field(..., description="Thời gian cập nhật gần nhất")


class DocumentListResponse(BaseModel):
    """Danh sách tổng hợp toàn bộ tài liệu trong kho."""
    total_documents: int
    total_chunks: int
    documents: List[DocumentItem]


class ReindexResponse(BaseModel):
    """Kết quả sau khi kích hoạt tái nạp chỉ mục toàn bộ kho tài liệu."""
    status: str
    files_indexed: int
    total_chunks: int
    elapsed_seconds: float
    message: str


class HealthResponse(BaseModel):
    """Trạng thái sức khỏe toàn diện của hệ thống Enterprise Assistant."""
    status: str
    chromadb_connected: bool
    chromadb_total_chunks: int
    llm_backend: str
    llm_connected: bool
    active_sessions_count: int
    total_documents: int

