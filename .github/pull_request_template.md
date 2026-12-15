## 1. Việc đã làm
- Mô tả ngắn gọn thay đổi chính trong Pull Request này.

## 2. Vì sao thực hiện
- Giải thích mục đích kỹ thuật hoặc vấn đề cần giải quyết.

## 3. Bằng chứng kiểm chứng
- [ ] Đã chạy kiểm thử cục bộ:
  ```bash
  # Dán lệnh và kết quả pytest chạy trên máy cục bộ tại đây
  ```

## 4. Phần AI hỗ trợ & Phần tự kiểm tra
- **AI-assisted:** (Ghi rõ phần nào được trợ lý AI hỗ trợ và phần nào bạn đã tự đọc/chỉnh sửa kiểm chứng)

## 5. Điểm cần soi kỹ (Self-Review Checklist)
- [ ] Đúng kiến trúc & luồng thiết kế đã thống nhất
- [ ] Không sửa test để né lỗi
- [ ] Không có lỗ hổng đường dẫn (`Path Traversal`), `eval()`, hay lỗi bảo mật
- [ ] Không lọt `.env`, API key, mật khẩu hoặc dữ liệu riêng tư
- [ ] Không thêm thư viện ngoài `requirements.txt` khi chưa cần thiết
