from core.data_engine import AQIDataEngine
from core.source_analyzer import AQISourceAnalyzer
import os
import time

def run_pipeline():
    print("="*60)
    print("🚀 PIPELINE PHÂN TÍCH VÀ HUẤN LUYỆN AI TOÀN CẦU")
    print("="*60)
    
    start_time = time.time()
    
    # 1. KHAI BÁO ĐƯỜNG DẪN (Kiểm tra tệp tin)
    DATA_INPUT = 'global air pollution dataset.csv'
    GEO_INPUT = 'worldcities.csv'
    OUTPUT_FILE = 'analyzed_global_aqi_with_geo.csv'

    if not os.path.exists(DATA_INPUT) or not os.path.exists(GEO_INPUT):
        print("❌ LỖI: Thiếu tệp đầu vào! Vui lòng kiểm tra 'dataset' và 'worldcities'.")
        return

    # 2. GIAI ĐOẠN 1: KỸ NGHỆ DỮ LIỆU (Data Engineering)
    print("\n[BƯỚC 1/3]: Đang xử lý dữ liệu thô...")
    engine = AQIDataEngine(DATA_INPUT)
    
    if not engine.load_data(): return
    engine.clean_data_logic()
    engine.engineer_features()
    engine.merge_geographic_coordinates(GEO_INPUT)
    
    df_processed = engine.get_processed_data()
    if df_processed.empty:
        print("❌ LỖI: Không có dữ liệu sau khi xử lý!")
        return

    # 3. GIAI ĐOẠN 2: TRÍ TUỆ NHÂN TẠO (Machine Learning)
    print("\n[BƯỚC 2/3]: AI đang phân tích nguồn ô nhiễm...")
    analyzer = AQISourceAnalyzer(n_clusters=4)
    
    # AI tự học quy luật (K-Means)
    df_clustered = analyzer.train_clustering_model(df_processed)
    # Định danh nguồn thải dựa trên đặc trưng vật lý
    final_df, cluster_map = analyzer.identify_cluster_characteristics(df_clustered)

    # 4. GIAI ĐOẠN 3: ĐÓNG GÓI VÀ BÁO CÁO
    print("\n[BƯỚC 3/3]: Đang tổng hợp kết quả...")
    
    # Thống kê phân phối nguồn thải
    print("-" * 40)
    print(f"{'NGUỒN Ô NHIỄM':<35} | {'SỐ LƯỢNG':<10}")
    print("-" * 40)
    summary = final_df['source_type'].value_counts()
    for source, count in summary.items():
        print(f"{source:<35} | {count:<10}")
    print("-" * 40)

    # Xuất file CSV "Siêu cấp"
    final_df.to_csv(OUTPUT_FILE, index=False)
    
    end_time = time.time()
    duration = round(end_time - start_time, 2)
    
    print(f"\n✅ HOÀN THÀNH: '{OUTPUT_FILE}' đã sẵn sàng.")
    print(f"⏱️ Tổng thời gian xử lý: {duration} giây.")
    print("="*60)

if __name__ == "__main__":
    run_pipeline()