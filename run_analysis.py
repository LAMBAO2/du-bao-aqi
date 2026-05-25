import pandas as pd
import numpy as np
import os
import time
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def run_vip_pipeline():
    print("\033[1;33m" + "="*75)
    print("🚀 ELDORADO PIPELINE: PHÂN CỤM KHÍ QUYỂN ĐA BIẾN AI (VIP METEOROLOGICAL)")
    print("="*75 + "\033[0m")
    
    start_time = time.time()
    
    # 1. ĐỊNH NGHĨA FILE VÀO VÀ FILE RA
    DATA_INPUT = 'global_air_quality_2014_2025.csv'
    GEO_INPUT = 'worldcities.csv'
    OUTPUT_FILE = 'analyzed_global_aqi_with_geo.csv'

    # Kiểm tra sự tồn tại của file trước khi chạy
    if not os.path.exists(DATA_INPUT):
        print(f"\033[1;31m❌ LỖI: Không tìm thấy file dữ liệu VIP '{DATA_INPUT}' trong thư mục!\033[0m")
        return
    if not os.path.exists(GEO_INPUT):
        print(f"\033[1;31m❌ LỖI: Không tìm thấy file tọa độ địa lý '{GEO_INPUT}' trong thư mục!\033[0m")
        return

    # 2. BƯỚC 1: NẠP VÀ LÀM SẠCH DỮ LIỆU KHÍ QUYỂN
    print("\n\033[1;34m[BƯỚC 1/4]: Đang nạp và làm sạch dữ liệu...\033[0m")
    df = pd.read_csv(DATA_INPUT)
    
    # Lọc bỏ các dòng bị khuyết thiếu (Null values) của các biến cốt lõi
    essential_cols = [
        'PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'NO2 (ug/m3)', 'O3 (ug/m3)', 'AQI',
        'Wind_Speed (km/h)', 'Humidity (%)', 'Industry_Growth_%'
    ]
    df = df.dropna(subset=essential_cols)
    print(f"   - Đã nạp thành công: {len(df):,} dòng dữ liệu gốc sạch.")

    # 3. BƯỚC 2: GHÉP TỌA ĐỘ ĐỊA LÝ KHÔNG GIAN (SPATIAL JOIN)
    print("\n\033[1;34m[BƯỚC 2/4]: Đang ánh xạ tọa độ địa lý thông minh (Bỏ khoảng trắng)...\033[0m")
    try:
        geo_df = pd.read_csv(GEO_INPUT)
        df['city_spaceless'] = df['City'].str.lower().str.strip().str.replace(' ', '')
        df['country_lower'] = df['Country'].str.lower().str.strip()
        
        geo_df['city_spaceless_ascii'] = geo_df['city_ascii'].str.lower().str.strip().str.replace(' ', '')
        geo_df['country_lower'] = geo_df['country'].str.lower().str.strip()
        
        # Loại bỏ các tọa độ trùng lặp của cùng một thành phố trong bảng danh bạ địa lý
        geo_df = geo_df.drop_duplicates(subset=['city_spaceless_ascii', 'country_lower'])
        
        # Thực hiện ghép nối bằng phương pháp Inner Join
        df = pd.merge(df, geo_df[['city_spaceless_ascii', 'country_lower', 'lat', 'lng']], 
                      left_on=['city_spaceless', 'country_lower'], 
                      right_on=['city_spaceless_ascii', 'country_lower'], 
                      how='inner')
        
        # Xóa các cột chuẩn hóa tạm thời để giữ file đầu ra gọn nhẹ
        df = df.drop(columns=['city_spaceless', 'city_spaceless_ascii'])
        print(f"   - Định vị thành công trạm địa lý: Khớp thành công {len(df):,} dòng dữ liệu đô thị.")
    except Exception as e:
        print(f"\033[1;31m❌ LỖI ghép tọa độ địa lý: {e}\033[0m")
        return

    # 4. BƯỚC 3: PHÂN TÍCH VÀ PHÂN CỤM NGUỒN THẢI KHÍ QUYỂN (K-MEANS)
    print("\n\033[1;34m[BƯỚC 3/4]: AI đang chạy K-Means kết hợp Khí tượng & Phát triển...\033[0m")
    cluster_features = [
        'PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'NO2 (ug/m3)', 'O3 (ug/m3)', 
        'CO (mg/m3)', 'SO2 (ug/m3)', 'Wind_Speed (km/h)', 'Humidity (%)', 'Industry_Growth_%'
    ]
    X_cluster = df[cluster_features]
    
    try:
        # Chuẩn hóa Z-Score 
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_cluster)
        
        # Khởi tạo mô hình K-Means với 4 cụm nguồn phát thải thực tế
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        df['cluster'] = kmeans.fit_predict(X_scaled)
        centroids = kmeans.cluster_centers_
        
        cluster_labels = {}
        for i in range(4):
            pm25_c = centroids[i, 0]     
            no2_c = centroids[i, 2]       
            wind_c = centroids[i, 6]      
            industry_c = centroids[i, 8]  

            if pm25_c > 0.3 and wind_c < -0.2:
                cluster_labels[i] = "O nhiem Bui min - Lang gio tich tu (PM - Low Dispersion)"
            elif no2_c > 0.4 and industry_c > 0.3:
                cluster_labels[i] = "Do thi Cong nghiep - Khi thai mat do cao (Industrial & Urban)"
            elif no2_c > 0.3:
                cluster_labels[i] = "Do thi Dong duc - Phat thai Giao thong (Traffic Emission)"
            else:
                cluster_labels[i] = "Khi hau Nen sach - Thong gio tot (Clean Background)"
        df['source_type'] = df['cluster'].map(cluster_labels)
        df = df.drop(columns=['cluster'])
        print("   - Đã hoàn tất phân cụm khí hậu - ô nhiễm tích hợp thành công.")
    except Exception as e:
        print(f"\033[1;31m❌ LỖI phân cụm học máy K-Means: {e}\033[0m")
        return

    # 5. BƯỚC 4: XUẤT FILE SẠCH DÀNH CHO HỆ THỐNG VIP CHẠY LIVE
    print("\n\033[1;34m[BƯỚC 4/4]: Đang đóng gói dữ liệu và xuất file...\033[0m")
    try:
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"\033[1;32m✅ ĐÃ XUẤT FILE THÀNH CÔNG: '{OUTPUT_FILE}'\033[0m")
    except Exception as e:
        print(f"\033[1;31m❌ LỖI ghi file đầu ra: {e}\033[0m")
        return

    print("\n" + "-"*65)
    print(f"{'PHÂN CỤM KHÍ QUYỂN / MÔI TRƯỜNG':<48} | {'SỐ MẪU':<10}")
    print("-"*65)
    summary = df['source_type'].value_counts()
    for source, count in summary.items():
        print(f"{source:<48} | {count:<10,}")
    print("-"*65)

    elapsed = time.time() - start_time
    print(f"\n⏱️ Tổng thời gian thực thi Pipeline: \033[1;32m{elapsed:.2f} giây\033[0m")
    print("\033[1;33m" + "="*75 + "\033[0m")

if __name__ == "__main__":
    run_vip_pipeline()