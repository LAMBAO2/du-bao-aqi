import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

class AQISourceAnalyzer:
    r"""
    MODULE 2: AI SOURCE ANALYZER (Bản nâng cấp Khoa học dữ liệu)
    Sử dụng thuật toán K-Means để phân cụm đặc tính vật lý của ô nhiễm.
    Cơ chế tối ưu hóa: $J = \sum_{j=1}^{k} \sum_{i=1}^{n} \| x_i^{(j)} - c_j \|^2$
    """
    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=15)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_cols = [
            'CO AQI Value', 'Ozone AQI Value', 
            'NO2 AQI Value', 'PM2.5 AQI Value',
            'pm25_to_no2_ratio', 'traffic_index'
        ]

    def train_clustering_model(self, df):
        print(f">>> AI đang học quy luật từ {len(df)} điểm dữ liệu...")
        data = df[self.feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        scaled_data = self.scaler.fit_transform(data)
        
        self.kmeans.fit(scaled_data)
        df['cluster_id'] = self.kmeans.labels_
        self.is_trained = True

        if len(scaled_data) > 1000:
            score = silhouette_score(scaled_data[:2000], self.kmeans.labels_[:2000])
            print(f"📊 Chỉ số Silhouette (Độ tách biệt cụm): {round(score, 3)}")
        
        return df

    def identify_cluster_characteristics(self, df):
        if not self.is_trained: return df, {}
        cluster_means = df.groupby('cluster_id')[self.feature_cols + ['AQI Value']].mean()
        global_means = df[self.feature_cols + ['AQI Value']].mean()
        
        cluster_names = {}
        for cid, row in cluster_means.iterrows():
            if row['AQI Value'] < global_means['AQI Value'] * 0.7:
                name = "Vùng Xanh / Trong lành"
            elif row['traffic_index'] > global_means['traffic_index'] * 1.3:
                name = "Giao thông / Khí thải đô thị"
            elif row['pm25_to_no2_ratio'] > global_means['pm25_to_no2_ratio'] * 1.5:
                name = "Bụi mịn (Xây dựng/Tự nhiên)"
            else:
                name = "Công nghiệp / Nguồn hỗn hợp"
            
            cluster_names[cid] = name
            print(f"--- Cụm {cid}: {name} (PM2.5: {round(row['PM2.5 AQI Value'],1)})")

        df['source_type'] = df['cluster_id'].map(cluster_names)
        return df, cluster_names

    def get_expert_recommendation(self, source_type):
        recs = {
            "Vùng Xanh / Trong lành": {
                "desc": "Chất lượng không khí tuyệt vời.",
                "action": "Lý tưởng cho tập thể dục ngoài trời và thông gió tự nhiên."
            },
            "Giao thông / Khí thải đô thị": {
                "desc": "Nhiều khí NO2 và bụi siêu mịn từ động cơ xe.",
                "action": "Tránh đi bộ sát lòng đường. Sử dụng khẩu trang có lớp than hoạt tính."
            },
            "Bụi mịn (Xây dựng/Tự nhiên)": {
                "desc": "Nồng độ bụi PM2.5 cao từ công trình hoặc tự nhiên.",
                "action": "Ưu tiên khẩu trang N95/FFP2. Sử dụng máy lọc không khí màng HEPA."
            },
            "Công nghiệp / Nguồn hỗn hợp": {
                "desc": "Chứa hỗn hợp khí độc và bụi kim loại.",
                "action": "Đóng cửa sổ. Nhóm người nhạy cảm nên hạn chế ra ngoài."
            }
        }
        return recs.get(source_type, {"desc": "Dữ liệu đang cập nhật", "action": "Thận trọng khi ra ngoài."})