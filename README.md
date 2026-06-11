# 🛡️ Ứng dụng Phát hiện Giao dịch Gian lận trên Nền tảng Streamlit

Hệ thống cung cấp một giải pháp giao diện trực quan hóa dữ liệu và vận hành mô hình máy học chuyên sâu giúp phân loại và phát hiện rủi ro gian lận tài chính một cách tức thời dựa trên cấu trúc mô hình gốc từ Jupyter Notebook.

## 🗂️ Mô hình thuật toán ứng dụng
- **Thuật toán cốt lõi:** `RandomForestClassifier` (Rừng cây quyết định ngẫu nhiên).
- **Bộ biến đầu vào (X):** Gom gồm 14 đặc trưng số học liên tục từ `X_1` đến `X_14`.
- **Biến mục tiêu đầu ra (y):** Cột `default` diễn giải trạng thái nhị phân:
  - `0`: Giao dịch an toàn / bình thường.
  - `1`: Giao dịch phát hiện bất thường, rủi ro gian lận.

## 🛠️ Hướng dẫn cài đặt hệ thống

Môi trường khuyến nghị vận hành ổn định tối thiểu: **Python 3.9 đến 3.12**.

1. **Tải mã nguồn và cài đặt toàn bộ thư viện liên quan:**
   ```bash
   pip install -r requirements.txt
