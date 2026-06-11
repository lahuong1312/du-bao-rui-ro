import streamlit as tf # Sử dụng alias chuẩn cho ứng dụng
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# -----------------------------------------------------------------------------
# 1. CẤU HÌNH TRANG ĐẦU TIÊN (MANDATORY)
# -----------------------------------------------------------------------------
st.set_page_config(
    layout="wide",
    page_title="Hệ thống Phát hiện Giao dịch Gian lận",
    page_icon="🛡️"
)

# -----------------------------------------------------------------------------
# 2. CÁC HÀM CẮT/NẠP DỮ LIỆU DÙNG CHUNG CÓ CACHE
# -----------------------------------------------------------------------------
@st.cache_data
def load_data(file_bytes, file_name):
    """Nạp dữ liệu từ bytes để tối ưu hóa việc hash cache"""
    try:
        if file_name.endswith('.csv'):
            df = pd.read_csv(file_bytes)
        elif file_name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file_bytes)
        else:
            return None
        return df
    except Exception as e:
        st.error(f"Lỗi khi đọc file dữ liệu: {e}")
        return None

# Định nghĩa danh sách biến đầu vào chuẩn theo notebook
FEATURES = [f"X_{i}" for i in range(1, 15)]
TARGET = "default"

# -----------------------------------------------------------------------------
# 3. THÀNH PHẦN 1: SIDEBAR — VÙNG CẤU HÌNH
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Cấu hình & Tải dữ liệu")
    
    # Tải file dữ liệu huấn luyện mẫu
    uploaded_file = st.file_uploader(
        "Tải lên dữ liệu huấn luyện (.csv, .xlsx)", 
        type=["csv", "xlsx"],
        help="Chọn file dữ liệu có cấu trúc chứa các cột X_1 đến X_14 và cột mục tiêu 'default'"
    )
    
    st.divider()
    st.subheader("🤖 Tham số mô hình AI")
    st.caption("Thuật toán mặc định: Random Forest")
    
    # Các siêu tham số trích xuất từ mô hình huấn luyện
    n_estimators = st.slider(
        "Số lượng cây (n_estimators)", 
        min_value=10, max_value=500, value=100, step=10,
        help="Số lượng cây quyết định trong rừng độc lập."
    )
    
    criterion = st.selectbox(
        "Tiêu chí đo lường (criterion)",
        options=["gini", "entropy", "log_loss"],
        index=0,
        help="Hàm đo lường chất lượng phân tách các nút."
    )
    
    max_depth = st.slider(
        "Độ sâu tối đa (max_depth)",
        min_value=1, max_value=50, value=15, step=1,
        help="Độ sâu tối đa giới hạn của mỗi cây quyết định."
    )
    
    # Đưa các tham số ít tinh chỉnh vào expander nâng cao
    with st.expander("Tham số nâng cao"):
        random_state = st.number_input(
            "Mã ngẫu nhiên (random_state)",
            min_value=0, value=42, step=1,
            help="Đảm bảo tính tái lập kết quả phân tách dữ liệu và mô hình."
        )
        test_size = st.slider(
            "Tỷ lệ dữ liệu kiểm tra (Test size)",
            min_value=0.1, max_value=0.5, value=0.3, step=0.05,
            help="Tỷ lệ chia tập dữ liệu để đánh giá độc lập mô hình."
        )

    st.divider()
    # Nút bấm duy nhất kích hoạt huấn luyện
    train_clicked = st.button(
        "🚀 Huấn luyện mô hình", 
        type="primary", 
        use_container_width=True,
        help="Bấm để kích hoạt quá trình xây dựng mô hình với các tham số đã chọn."
    )

# -----------------------------------------------------------------------------
# 4. THÀNH PHẦN 2: HEADER — VÙNG ĐỊNH HƯỚNG
# -----------------------------------------------------------------------------
st.title("🛡️ Ứng dụng Phát hiện Giao dịch Gian lận")
st.caption("Giải pháp máy học giúp tự động phân loại, nhận diện sớm các giao dịch có dấu hiệu bất thường và rủi ro cao.")

if uploaded_file is None:
    st.info("💡 Vui lòng tải tệp dữ liệu mẫu (.csv hoặc .xlsx) ở thanh cấu hình bên trái để bắt đầu khám phá.")
    st.stop()

# Đã nạp file thành công
df_main = load_data(uploaded_file, uploaded_file.name)

if df_main is None:
    st.error("Không thể xử lý dữ liệu. Vui lòng kiểm tra lại định dạng tệp.")
    st.stop()

# Kiểm tra sự tồn tại của các cột cấu trúc thiết yếu
missing_features = [col for col in FEATURES if col not in df_main.columns]
if missing_features or (TARGET not in df_main.columns):
    st.error(f"Dữ liệu thiếu các cột bắt buộc: {', '.join(missing_features)} hoặc cột mục tiêu '{TARGET}'.")
    st.stop()

st.caption(f"📁 Đang sử dụng tệp: `{uploaded_file.name}` | Quy mô dữ liệu: **{df_main.shape[0]:,}** dòng, **{df_main.shape[1]}** cột.")
st.divider()

# -----------------------------------------------------------------------------
# 5. KHỐI HUẤN LUYỆN (Chạy khi bấm nút, lưu kết quả vào session_state)
# -----------------------------------------------------------------------------
if train_clicked:
    with st.spinner("⏳ Hệ thống đang tiến hành huấn luyện mô hình Random Forest..."):
        X = df_main[FEATURES]
        y = df_main[TARGET]
        
        # Chia dữ liệu huấn luyện
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Thiết lập mô hình
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        # Dự đoán đánh giá
        y_pred = model.predict(X_test)
        y_probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Lưu trữ trạng thái bền vững
        st.session_state['fitted_model'] = model
        st.session_state['evaluation_metrics'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'y_test': y_test.tolist(),
            'y_pred': y_pred.tolist(),
            'y_probs': y_probs.tolist() if y_probs is not None else None,
            'report': classification_report(y_test, y_pred, output_dict=True)
        }
        st.success("🎉 Huấn luyện mô hình hoàn tất thành công! Mời chuyển sang tab 'Kết quả huấn luyện' để xem chi tiết.")

# -----------------------------------------------------------------------------
# 6. KHỐI TABS HIỂN THỊ NỘI DUNG CHÍNH
# -----------------------------------------------------------------------------
tab_overview, tab_viz, tab_metrics, tab_inference = st.tabs([
    "📊 Tổng quan dữ liệu", 
    "📈 Trực quan hóa dữ liệu", 
    "🎯 Kết quả huấn luyện & Kiểm định", 
    "🔮 Sử dụng mô hình dự báo"
])

# --- TAB 1: TỔNG QUAN DỮ LIỆU ---
with tab_overview:
    st.subheader("Phân tích tổng thể tập dữ liệu")
    
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Tổng số dòng ghi nhận", f"{df_main.shape[0]:,}")
    col_m2.metric("Số lượng đặc trưng đầu vào", f"{len(FEATURES)} biến")
    col_m3.metric("Dung lượng tệp dữ liệu", f"{uploaded_file.size / (1024*1024):.2f} MB")
    
    st.write("#### 🔍 Xem trước dữ liệu thô (5 hàng đầu tiên)")
    st.dataframe(df_main.head(5), use_container_width=True)
    
    st.write("#### 📉 Chỉ số thống kê mô tả (Chỉ các biến đưa vào mô hình)")
    all_model_cols = FEATURES + [TARGET]
    st.dataframe(df_main[all_model_cols].describe().T, use_container_width=True)

# --- TAB 2: TRỰC QUAN HÓA DỮ LIỆU ---
with tab_viz:
    st.subheader("Biểu đồ phân phối & Phân tích các biến")
    
    # Biến mục tiêu 'default' luôn ưu tiên hàng đầu
    st.write("#### 1. Phân phối của Biến mục tiêu (default)")
    target_counts = df_main[TARGET].value_counts().reset_index()
    target_counts.columns = ['Trạng thái', 'Số lượng']
    target_counts['Trạng thái'] = target_counts['Trạng thái'].map({0: "0 (Bình thường)", 1: "1 (Gian lận)"})
    
    fig_target = px.bar(
        target_counts, x='Trạng thái', y='Số lượng',
        color='Trạng thái', color_discrete_sequence=px.colors.qualitative.Set2,
        title="Tỷ lệ mất cân bằng của các lớp dữ liệu",
        height=350
    )
    st.plotly_chart(fig_target, use_container_width=True)
    
    st.write("#### 2. Phân tích phân phối của các đặc trưng (X_1 -> X_14)")
    # Cho phép người dùng tùy chọn hiển thị động các biến
    selected_features = st.multiselect(
        "Chọn các đặc trưng muốn trực quan hóa:", 
        options=FEATURES, 
        default=FEATURES[:4],
        help="Hệ thống tự động hiển thị 4 biến đầu tiên dưới dạng lưới 2x2. Bạn có thể thay đổi tùy ý."
    )
    
    if selected_features:
        # Chia lưới hiển thị linh hoạt 2 cột
        cols_viz = st.columns(2)
        for idx, feature in enumerate(selected_features):
            current_col = cols_viz[idx % 2]
            with current_col:
                fig_feat = px.histogram(
                    df_main, x=feature, color=df_main[TARGET].astype(str),
                    marginal="box", 
                    color_discrete_map={"0": "#2ca02c", "1": "#d62728"},
                    labels={"color": "default"},
                    title=f"Phân phối đặc trưng {feature} theo biến mục tiêu",
                    height=350, opacity=0.7, barmode='overlay'
                )
                st.plotly_chart(fig_feat, use_container_width=True)
    else:
        st.warning("Vui lòng chọn ít nhất một đặc trưng để hiển thị biểu đồ.")

# --- TAB 3: KẾT QUẢ HUẤN LUYỆN & KIỂM ĐỊNH ---
with tab_metrics:
    st.subheader("Đánh giá độ chính xác & Hiệu năng mô hình")
    
    if 'evaluation_metrics' not in st.session_state:
        st.info("📢 Mô hình chưa được huấn luyện bằng tập tham số cấu hình hiện tại. Vui lòng nhấn nút '🚀 Huấn luyện mô hình' ở thanh Sidebar bên trái.")
    else:
        metrics = st.session_state['evaluation_metrics']
        
        # Hiển thị các chỉ tiêu dạng Thẻ đo lường
        col_t1, col_t2, col_t3, col_t4 = st.columns(4)
        col_t1.metric("Accuracy (Độ chính xác)", f"{metrics['accuracy']:.4f}")
        col_t2.metric("Precision (Độ chuẩn xác)", f"{metrics['precision']:.4f}")
        col_t3.metric("Recall (Độ nhạy)", f"{metrics['recall']:.4f}")
        col_t4.metric("F1-Score (Điểm F1)", f"{metrics['f1']:.4f}")
        
        st.write("#### 📋 Chi tiết báo cáo phân loại (Classification Report)")
        report_df = pd.DataFrame(metrics['report']).transpose()
        st.dataframe(report_df.style.format(precision=4), use_container_width=True)
        
        # Vẽ Ma trận nhầm lẫn bằng Plotly
        st.write("#### 🧩 Ma trận nhầm lẫn (Confusion Matrix)")
        cm = confusion_matrix(metrics['y_test'], metrics['y_pred'])
        
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Dự đoán Bình thường (0)', 'Dự đoán Gian lận (1)'],
            y=['Thực tế Bình thường (0)', 'Thực tế Gian lận (1)'],
            colorscale='Blues',
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16},
            showscale=True
        ))
        fig_cm.update_layout(
            title="Ma trận nhầm lẫn trên tập kiểm tra (Test Set)",
            xaxis_title="Nhãn dự đoán",
            yaxis_title="Nhãn thực tế",
            height=400
        )
        st.plotly_chart(fig_cm, use_container_width=True)

# --- TAB 4: SỬ DỤNG MÔ HÌNH DỰ BÁO ---
with tab_inference:
    st.subheader("Vận hành mô hình dự toán thời gian thực")
    
    if 'fitted_model' not in st.session_state:
        st.info("📢 Không tìm thấy mô hình khả dụng để dự báo. Vui lòng nhấn nút '🚀 Huấn luyện mô hình' ở thanh Sidebar trước.")
    else:
        model = st.session_state['fitted_model']
        
        mode = st.radio(
            "Chọn phương thức nhập dữ liệu đầu vào:",
            options=["Nhập thủ công thông số đơn lẻ", "Tải tệp danh sách hàng loạt (X_test)"],
            horizontal=True
        )
        
        # --- CHẾ ĐỘ 1: NHẬP THỦ CÔNG ---
        if mode == "Nhập thủ công thông số đơn lẻ":
            st.write("📝 Định cấu hình giá trị đầu vào cho các đặc trưng (Mặc định lấy theo giá trị trung vị dữ liệu mẫu):")
            
            with st.form("single_prediction_form"):
                # Thiết kế giao diện nhập liệu phân chia thành 2 cột cho gọn
                col_inp1, col_inp2 = st.columns(2)
                input_data = {}
                
                for idx, feature in enumerate(FEATURES):
                    # Lấy giá trị mặc định làm điểm trung vị đảm bảo tính logic an toàn
                    default_median = float(df_main[feature].median())
                    min_val = float(df_main[feature].min())
                    max_val = float(df_main[feature].max())
                    
                    target_col = col_inp1 if idx % 2 == 0 else col_inp2
                    with target_col:
                        input_data[feature] = st.number_input(
                            f"Nhập thông số {feature}",
                            value=default_median,
                            format="%.6f",
                            help=f"Khoảng giá trị trong tệp huấn luyện: [{min_val:.4f} -> {max_val:.4f}]"
                        )
                
                submit_predict = st.form_submit_button("🔍 Tiến hành phân tích giao dịch")
            
            if submit_predict:
                # Chuyển đổi dữ liệu nhập sang mảng DataFrame chuẩn
                input_df = pd.DataFrame([input_data])
                
                # Thực hiện dự đoán
                pred_class = model.predict(input_df)[0]
                pred_proba = model.predict_proba(input_df)[0]
                
                st.write("### 🔔 Kết quả kiểm định trực tuyến:")
                if pred_class == 1:
                    st.error(f"🚨 **CẢNH BÁO:** Giao dịch này được nhận diện có nguy cơ **GIAN LẬN/RỦI RO CAO** (Xác suất rủi ro: {pred_proba[1]*100:.2f}%)")
                else:
                    st.success(f"✅ **AN TOÀN:** Giao dịch được thẩm định ở trạng thái **BÌNH THƯỜNG** (Xác suất an toàn: {pred_proba[0]*100:.2f}%)")
                
                # Hiển thị trực quan thanh Gauge xác suất rủi ro
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = pred_proba[1] * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Thang đo mức độ rủi ro (%)", 'font': {'size': 18}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickwidth': 1},
                        'bar': {'color': "darkred" if pred_class == 1 else "darkgreen"},
                        'steps': [
                            {'range': [0, 30], 'color': 'lightgreen'},
                            {'range': [30, 70], 'color': 'lightyellow'},
                            {'range': [70, 100], 'color': 'lightpink'}
                        ],
                    }
                ))
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)

        # --- CHẾ ĐỘ 2: DỰ BÁO HÀNG LOẠT QUA FILE ---
        elif mode == "Tải tệp danh sách hàng loạt (X_test)":
            st.write("📂 Tải lên một tệp Excel hoặc CSV mới chứa đầy đủ 14 biến cấu trúc đặc trưng để xử lý hàng loạt.")
            
            batch_file = st.file_uploader(
                "Tải lên tệp dữ liệu cần dự báo", 
                type=["csv", "xlsx"],
                key="batch_uploader"
            )
            
            if batch_file is not None:
                df_batch = load_data(batch_file, batch_file.name)
                if df_batch is not None:
                    # Kiểm tra tính đồng bộ của các trường thông tin đặc trưng
                    missing_batch_cols = [col for col in FEATURES if col not in df_batch.columns]
                    
                    if missing_batch_cols:
                        st.error(f"Tệp tải lên không hợp lệ. Thiếu các cột đặc trưng sau: {', '.join(missing_batch_cols)}")
                    else:
                        # Thực hiện dự báo hàng loạt
                        X_batch = df_batch[FEATURES]
                        batch_preds = model.predict(X_batch)
                        batch_probs = model.predict_proba(X_batch)[:, 1]
                        
                        # Tạo bản sao kết quả đầu ra tránh ghi đè dữ liệu gốc
                        df_result = df_batch.copy()
                        df_result['Du_bao_Rui_ro'] = batch_preds
                        df_result['Xac_suat_Gian_lan'] = batch_probs
                        
                        st.success(f"🎯 Xử lý thành công dữ liệu hàng loạt! Đã quét qua **{df_result.shape[0]:,}** bản ghi.")
                        
                        # Thống kê nhanh số ca phát hiện rủi ro
                        num_frauds = int(np.sum(batch_preds == 1))
                        pct_frauds = (num_frauds / len(batch_preds)) * 100
                        st.metric("Số lượng giao dịch gian lận phát hiện", f"{num_frauds:,} ca", f"Tỷ lệ rủi ro: {pct_frauds:.2f}%", delta_color="inverse")
                        
                        st.write("#### 📋 Bảng dữ liệu kết quả phân loại chi tiết:")
                        st.dataframe(df_result, use_container_width=True)
                        
                        # Chuẩn bị dữ liệu tải xuống dưới định dạng CSV
                        csv_data = df_result.to_csv(index=False, encoding='utf-8-sig')
                        st.download_button(
                            label="📥 Tải về bảng kết quả dự báo (.CSV)",
                            data=csv_data,
                            file_name="Ket_qua_du_bao_gian_lan_hang_loat.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
