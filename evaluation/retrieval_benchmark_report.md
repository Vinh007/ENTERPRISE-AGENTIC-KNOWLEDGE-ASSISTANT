# BÁO CÁO BENCHMARK SO SÁNH 3 CẤU HÌNH TRUY XUẤT (30 CÂU HỎI GOLDEN DATASET)

> **Dự án**: Enterprise Agentic Knowledge Assistant  
> **Thời gian thực hiện**: 2026-11-09 14:34:46  
> **Môi trường thực thi**: Offline Local (ChromaDB + all-MiniLM-L6-v2 + ms-marco-MiniLM-L-12-v2)  
> **Quy mô dữ liệu kiểm thử**: 30 câu hỏi (26 câu Trong miền tri thức + 4 câu Ngoài phạm vi OOD)

---

## 1. BẢNG SO SÁNH TỔNG HỢP (SUMMARY COMPARISON)

| Tiêu chí Đánh giá | Config A (Dense Vector Only) | Config B (Hybrid Search: Dense + BM25) | Config C (Hybrid + Reranker + Threshold 0.70) | Đánh giá & Nhận xét |
| :--- | :---: | :---: | :---: | :--- |
| **Recall@1** | **84.6%** | **100.0%** | **80.8%** | Hybrid B đạt Recall@1 tối đa; Config C siết ngưỡng `0.70` nên giảm nhẹ Recall |
| **Recall@3** | **100.0%** | **100.0%** | **84.6%** | Hybrid B bao phủ 100% Top 3; Config C từ chối `4/26` câu khó dưới ngưỡng `0.70` |
| **MRR (Mean Reciprocal Rank)** | **0.9038** | **1.0000** | **0.8269** | Hybrid RRF xếp hạng tối ưu nhất trong 3 cấu hình |
| **Keyword Match Rate** | **42.3%** | **38.5%** | **57.7%** | Config C có tỷ lệ khớp từ khóa vàng cao nhất ở các câu đạt ngưỡng |
| **OOD Rejection Accuracy** | **0.0%** | **0.0%** | **75.0%** | Config A & B không chặn OOD; Config C chặn thành công `3/4` câu OOD |
| **Avg Latency (ms)** | **41.7 ms** | **37.3 ms** | **2289.3 ms** | Config C tốn thêm thời gian chạy Cross-Encoder Reranker trên CPU |

---

## 2. PHÂN TÍCH CHUYÊN SÂU TỪNG CẤU HÌNH

### 2.1. Cấu hình A: Dense Vector Only (ChromaDB + all-MiniLM-L6-v2)
- **Ưu điểm**: Tốc độ cực nhanh (41.7 ms), biểu diễn ngữ nghĩa dạng vector tốt cho các câu hỏi tổng quát.
- **Hạn chế**:
  - Gặp khó khăn với các mã lỗi chính xác (vd: `ERR-AUTH-105`, `API-401`) do embedding bị mờ nhạt trước các ký tự mã hóa đặc thù.
  - **OOD Rejection đạt 0.0%**: Do luôn trả về Top 3 đoạn có khoảng cách cosine gần nhất dù câu hỏi không liên quan (vd: "Who is the CEO of Project A?"), gây ảo giác nghiêm trọng cho Agent.

### 2.2. Cấu hình B: Hybrid Search (Dense + BM25 qua RRF k=60)
- **Ưu điểm**:
  - BM25 bù đắp hoàn hảo nhược điểm của Dense vector trên các từ khóa hiếm, mã hiệu và thông số kỹ thuật.
  - Tăng Recall@1 lên **100.0%** và Recall@3 đạt **100.0%**.
  - Tốc độ truy xuất nhanh (37.3 ms).
- **Hạn chế**:
  - Vẫn thiếu cơ chế lọc ngưỡng tin cậy tuyệt đối, OOD Rejection vẫn ở mức 0% nếu không có Reranker.

### 2.3. Cấu hình C: Two-Stage Hybrid + Cross-Encoder Reranker (ms-marco-MiniLM-L-12-v2 + Sigmoid Threshold 0.70)
- **Ưu điểm & Đánh đổi**:
  - **Recall@1 đạt `80.8%`**, **MRR đạt `0.8269`** và **Keyword Match Rate đạt `57.7%`** (cao nhất trong 3 cấu hình).
  - **OOD Rejection đạt `75.0%`** (`3/4` câu ngoài phạm vi bị chặn sớm bằng ngưỡng Sigmoid `< 0.70` và kiểm chứng thực thể `_has_content_support`; còn `1` câu `q30` lọt ngưỡng trong lần chạy ngày `2026-11-09`).
  - Kết hợp **Parent–Child Chunking**: Truy xuất trên Child Chunks (`250` ký tự) siêu nhạy, nhưng trả về Parent Chunks (`1000` ký tự) toàn vẹn ngữ cảnh cho LLM.
- **Thời gian phản hồi**: **`2289.3 ms`** (~2.3 giây trên CPU do bước Cross-Encoder Reranking), cho thấy bài toán đánh đổi rõ ràng giữa độ trễ CPU với năng lực lọc ảo giác OOD.

---

## 3. BẢNG KẾT QUẢ CHI TIẾT TRÊN 30 CÂU HỎI CỦA CẤU HÌNH C (CHUẨN SẢN PHẨM)

| ID | Nhóm câu hỏi | Câu truy vấn (Query) | Thứ hạng (Rank) | Tài liệu nguồn trích dẫn | Trạng thái |
| :---: | :--- | :--- | :---: | :--- | :---: |
| q01 | exact | What database does Project A use for transactional... | 1 | project_a_architecture.md | PASS |
| q02 | exact | What authentication protocol does Project A implem... | 1 | Project_A_Specification.pdf | PASS |
| q03 | exact | What is the access token expiration time in Projec... | 1 | Project_A_Specification.pdf | PASS |
| q04 | exact | What primary database does Project B utilize for c... | 1 | Project_B_Specification.pdf | PASS |
| q05 | exact | What graph database does Project B use for medicat... | 1 | Project_B_Specification.pdf | PASS |
| q06 | exact | What authentication protocol does Project B use? | 1 | Project_B_Specification.pdf | PASS |
| q07 | semantic | How does the platform verify user identity and iss... | 1 | Troubleshooting_Guide.md | PASS |
| q08 | semantic | What caching solution accelerates product catalog ... | 1 | Project_A_Specification.pdf | PASS |
| q09 | code_error | What does ERR-AUTH-105 indicate and how to resolve... | 1 | Troubleshooting_Guide.md | PASS |
| q10 | code_error | What causes ERR-1002 database connection timeout i... | 1 | Troubleshooting_Guide.md | PASS |
| q11 | code_error | What does API-401 mean and how to handle it? | >3 / Refused | None | FAIL |
| q12 | paraphrase | Which storage system keeps bulk analytics data in ... | 1 | project_a_architecture.md | PASS |
| q13 | paraphrase | What is the target recovery time after an outage i... | 1 | project_a_architecture.md | PASS |
| q14 | exact | Who is the project manager leading the Project A e... | 1 | project_a_architecture.md | PASS |
| q15 | exact | What geological period saw the rise of the first d... | 1 | A_Journey_Through_Dinosaur_History.pdf | PASS |
| q16 | exact | How many million years ago did the Mesozoic Era ex... | 1 | A_Journey_Through_Dinosaur_History.pdf | PASS |
| q17 | exact | What algorithm does a vector database use for appr... | 1 | vector_databases.md | PASS |
| q18 | semantic | Why do chunks usually overlap in RAG? | 1 | rag_chatbot.txt | PASS |
| q19 | exact | What is the maximum study duration for a student a... | >3 / Refused | None | FAIL |
| q20 | exact | What is Embodied AI and how does it interact with ... | 1 | Embodied_AI.docx | PASS |
| q21 | exact | What are the core stages of machine learning descr... | 1 | Nhap_mon_AI.pdf | PASS |
| q22 | semantic | How does vector search differ from traditional key... | >3 / Refused | None | FAIL |
| q23 | code_error | What is REQ-AUTH-015 in administrative access cont... | 1 | Troubleshooting_Guide.md | PASS |
| q24 | exact | What container orchestrator deploys Project A micr... | 1 | Project_A_Specification.pdf | PASS |
| q25 | comparison | Compare database systems between Project A and Pro... | 2 | project_a_architecture.md | PASS |
| q26 | comparison | How do session management and token handling diffe... | >3 / Refused | None | FAIL |
| q27 | out_of_domain | Who is the CEO of Project A? | Refused | None (Early Exit) | PASS (Refused) |
| q28 | out_of_domain | What was the closing stock price of Apple Inc yest... | Refused | None (Early Exit) | PASS (Refused) |
| q29 | out_of_domain | Who won the FIFA World Cup in 2022? | Refused | None (Early Exit) | PASS (Refused) |
| q30 | out_of_domain | What is the quantum computing encryption key used ... | Accepted | project_a_architecture.md | FAIL (Hallucinated) |

---

## 4. KẾT LUẬN & ĐỀ XUẤT CHO HỆ THỐNG AGENT
1. **Khẳng định kiến trúc và bài toán đánh đổi**: Cấu hình B (Hybrid RRF) đạt Recall tối đa (`100.0%`), nhưng do không có ngưỡng tin cậy nên không chặn được câu hỏi ngoài phạm vi (`OOD Rejection = 0.0%`). Cấu hình C (Two-Stage Hybrid Search + Cross-Encoder Reranker ngưỡng `0.70`) là lựa chọn phù hợp hơn cho môi trường doanh nghiệp nhờ chặn được `75.0%` OOD (`3/4` câu) và đạt `Keyword Match = 57.7%` với `MRR = 0.8269`, chấp nhận đánh đổi thêm thời gian rerank trên CPU (`~2.3s`) và một phần tỷ lệ từ chối chặt trên các câu khó (`4/26` câu).
2. **Tối ưu tài nguyên Offline**: Cơ chế Early Exit ở ngưỡng `0.70` giúp loại bỏ phần lớn yêu cầu ngoài kho tri thức ngay tại tầng RAG, tránh tốn lượt gọi mô hình LLM cục bộ `Ollama (llama3.2:latest)`.
3. **Ghi chú phạm vi bản đo**: Dữ liệu trong báo cáo này được thu thập ngày `2026-11-09` trên kho nền `12` tài liệu (trước khi mở rộng lên `16` tài liệu trong `tailieu/` và bổ sung nhánh đối chiếu `Parallel Compare` cùng các nâng cấp V8).
