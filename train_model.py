import pandas as pd
import numpy as np
import time
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

def train_dual_models():
    print("\033[1;33m" + "="*75)
    print("🚀 ELDORADO PIPELINE: HUẤN LUYỆN KÉP HỒI QUY & PHÂN LOẠI AQI (VIP DATASET)")
    print("="*75 + "\033[0m")

    # BƯỚC 1: TẢI DỮ LIỆU ĐÃ QUA TIỀN XỬ LÝ SẠCH
    DATA_PATH = 'analyzed_global_aqi_with_geo.csv'
    try:
        df = pd.read_csv(DATA_PATH)
        print("\033[1;32m✅ Tải cơ sở dữ liệu đã xử lý địa lý thành công.\033[0m")
    except Exception as e:
        print(f"\033[1;31m❌ LỖI: Không tìm thấy file {DATA_PATH}. Hãy chạy 'run_analysis.py' trước!\033[0m")
        return

    # BƯỚC 2: KHAI BÁO CÁC ĐẶC TRƯNG VÀ BIẾN MỤC TIÊU CHO BỘ DỮ LIỆU MỚI
    # Sử dụng nồng độ thực tế của 3 chất ô nhiễm chính làm đầu vào
    features_list = ['PM2.5 (ug/m3)', 'NO2 (ug/m3)', 'O3 (ug/m3)']
    target_col = 'AQI'

    for col in features_list + [target_col]:
        if col not in df.columns:
            print(f"\033[1;31m❌ LỖI: Dataset thiếu cột quan trọng '{col}'.\033[0m")
            return

    print(f"\033[1;36m🎯 Đặc trưng đầu vào (Physical Concentrations): {features_list}\033[0m")
    print(f"\033[1;36m🎯 Chỉ số mục tiêu cần dự báo (Target AQI): {target_col}\033[0m")

    # BƯỚC 3: CHUẨN BỊ DỮ LIỆU CHO CẢ 2 BÀI TOÁN (HỒI QUY & PHÂN LOẠI)
    def categorize_aqi(v):
        if v <= 50: return "Tot (Good)"
        elif v <= 100: return "Binh thuong (Moderate)"
        elif v <= 150: return "Kem (Unhealthy SG)"
        else: return "Nguy hai (Hazardous)"

    df['AQI_Label'] = df[target_col].apply(categorize_aqi)

    X = df[features_list]
    y_numeric = df[target_col]      
    y_category = df['AQI_Label']     

    # Chia dữ liệu huấn luyện và kiểm thử theo tỷ lệ 80/20 đồng bộ
    X_train, X_test, y_num_train, y_num_test, y_cat_train, y_cat_test = train_test_split(
        X, y_numeric, y_category, test_size=0.2, random_state=42
    )

    print(f"📊 Quy mô tập huấn luyện (Train set): {len(X_train):,} mẫu")
    print(f"📊 Quy mô tập kiểm thử (Test set): {len(X_test):,} mẫu")

    # BƯỚC 4: HUẤN LUYỆN MÔ HÌNH HỒI QUY (DỰ ĐOÁN ĐIỂM SỐ AQI)
    print("\n\033[1;34m>>> [1/2] Đang huấn luyện Mô hình Hồi quy (AQI Numeric Predictor)...\033[0m")
    start_reg = time.time()
    # Tối ưu hóa số lượng cây (n_estimators=100) để đảm bảo độ chính xác cao và chạy mượt mà
    regressor = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    regressor.fit(X_train, y_num_train)
    reg_time = time.time() - start_reg
    
    # Đánh giá Hồi quy
    y_num_pred = regressor.predict(X_test)
    r2 = r2_score(y_num_test, y_num_pred)
    mae = mean_absolute_error(y_num_test, y_num_pred)
    rmse = np.sqrt(mean_squared_error(y_num_test, y_num_pred))
    print(f"✅ Hoàn tất Regressor trong: {reg_time:.2f} giây")
    print(f"📊 Chỉ số R2 Score : \033[1;32m{r2:.4%}\033[0m (Độ khớp dữ liệu)")
    print(f"📊 Sai số MAE      : {mae:.2f} AQI")
    print(f"📊 Sai số RMSE     : {rmse:.2f} AQI")

    # BƯỚC 5: HUẤN LUYỆN MÔ HÌNH PHÂN LOẠI (DỰ ĐOÁN NHÃN CẢNH BÁO Y TẾ)
    print("\n\033[1;34m>>> [2/2] Đang huấn luyện Mô hình Phân loại (Health Category Classifier)...\033[0m")
    start_clf = time.time()
    classifier = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    classifier.fit(X_train, y_cat_train)
    clf_time = time.time() - start_clf
    
    # Đánh giá Phân loại
    y_cat_pred = classifier.predict(X_test)
    accuracy = classifier.score(X_test, y_cat_test)
    print(f"✅ Hoàn tất Classifier trong: {clf_time:.2f} giây")
    print(f"📊 Độ chính xác (Accuracy): \033[1;32m{accuracy:.2%}\033[0m")
    print("\n📝 Báo cáo phân loại chi tiết:")
    print(classification_report(y_cat_test, y_cat_pred))

    # BƯỚC 6: XUẤT CẢ 2 FILE MODEL KÈM DANH SÁCH TIÊU ĐỀ ĐẦU VÀO ĐỒNG BỘ
    reg_pack = {
        'model': regressor,
        'features': features_list
    }
    clf_pack = {
        'model': classifier,
        'features': features_list
    }
    
    joblib.dump(reg_pack, 'aqi_regressor_model.joblib')
    joblib.dump(clf_pack, 'aqi_classifier_model.joblib')
    
    print("\n\033[1;32m💾 ĐÃ XUẤT THÀNH CÔNG 2 FILE MÔ HÌNH CHUYÊN NGHIỆP:")
    print("   - 'aqi_regressor_model.joblib' (Chỉ số AQI)")
    print("   - 'aqi_classifier_model.joblib' (Cảnh báo y tế)\033[0m")

    # In ra trọng số vật lý của các biến
    print("\n\033[1;35m⚖️ TRỌNG SỐ VẬT LÝ CỦA CÁC BIẾN (FEATURE IMPORTANCE):\033[0m")
    for f, w in zip(features_list, regressor.feature_importances_):
        print(f"   - {f:<20}: {w:.4f} ({w*100:.2f}%)")

    # BƯỚC 7: VẼ KHUNG ĐỒ THỊ KÉP ĐÁNH GIÁ HIỆU NĂNG MÔ HÌNH
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    # Bên trái: Đồ thị Hồi quy thực tế vs Dự báo
    ax1.scatter(y_num_test, y_num_pred, alpha=0.3, color='teal', label='Mẫu dữ liệu thực tế')
    ax1.plot([y_num_test.min(), y_num_test.max()], [y_num_test.min(), y_num_test.max()], 'r--', lw=2, label='Đường chuẩn 1:1')
    ax1.set_xlabel('AQI Thực tế')
    ax1.set_ylabel('AQI Dự báo')
    ax1.set_title(f'Độ khớp Hồi quy (R2 = {r2:.2%})')
    ax1.grid(True)
    ax1.legend()

    # Bên phải: Ma trận nhầm lẫn (Confusion Matrix)
    cm = confusion_matrix(y_cat_test, y_cat_pred, labels=classifier.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classifier.classes_)
    disp.plot(cmap='Blues', ax=ax2, values_format='d', xticks_rotation=45)
    ax2.set_title('Ma trận nhầm lẫn Phân loại Cảnh báo')

    plt.suptitle("ELDORADO AI AQI ENGINE (VIP DATASET) - DIAGNOSTIC REPORT", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('aqi_dual_performance_report.png')
    print("\n\033[1;32m📸 Đã lưu đồ thị phân tích kép vào file 'aqi_dual_performance_report.png'\033[0m")
    print("\033[1;33m" + "="*75 + "\033[0m")
    plt.show()

if __name__ == "__main__":
    train_dual_models()