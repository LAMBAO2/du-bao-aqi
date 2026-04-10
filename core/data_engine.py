import pandas as pd
import numpy as np
from scipy import stats 
import os

class AQIDataEngine:
    def __init__(self, file_path):
        self.file_path = file_path
        self.raw_data = None
        self.clean_data = None
        self.pollutant_columns = ['CO AQI Value', 'Ozone AQI Value', 'NO2 AQI Value', 'PM2.5 AQI Value']

    def load_data(self):
        print("\n🔍 Đang nạp dữ liệu gốc...")
        for enc in ['utf-8', 'cp1252', 'latin1']:
            try:
                self.raw_data = pd.read_csv(self.file_path, encoding=enc)
                print(f"✅ Nạp thành công ({enc}): {len(self.raw_data)} dòng.")
                return True
            except: continue
        return False

    def clean_data_logic(self):
        if self.raw_data is None: return None
        df = self.raw_data.copy()
        df = df.dropna(subset=['Country', 'City', 'AQI Value'])

        # Chuẩn hóa tên để Merge
        df['match_city'] = df['City'].str.lower().str.strip().str.replace(" city", "", regex=False)
        df['match_country'] = df['Country'].str.lower().str.strip().str.replace("viet nam", "vietnam", regex=False)

        for col in self.pollutant_columns + ['AQI Value']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.dropna(subset=self.pollutant_columns)
        z_scores = np.abs(stats.zscore(df['AQI Value']))
        self.clean_data = df[z_scores < 3]
        return self.clean_data

    def engineer_features(self):
        if self.clean_data is None: return None
        df = self.clean_data.copy()
        df['pm25_to_no2_ratio'] = df['PM2.5 AQI Value'] / (df['NO2 AQI Value'] + 1)
        df['traffic_index'] = (df['CO AQI Value'] * 0.4) + (df['NO2 AQI Value'] * 0.6)
        self.clean_data = df
        return self.clean_data

    def merge_geographic_coordinates(self, geo_file_path):
        if self.clean_data is None: return None
        print(f">>> Đang gắn tọa độ địa lý...")
        try:
            geo_df = pd.read_csv(geo_file_path)
            # Sửa lỗi logic replace quan trọng ở đây
            geo_df['match_city'] = geo_df['city_ascii'].str.lower().str.strip().str.replace(" city", "", regex=False)
            geo_df['match_country'] = geo_df['country'].str.lower().str.strip().str.replace("viet nam", "vietnam", regex=False)
            
            geo_df = geo_df[['match_city', 'match_country', 'lat', 'lng']].drop_duplicates(subset=['match_city', 'match_country'])

            merged = pd.merge(self.clean_data, geo_df, on=['match_city', 'match_country'], how='inner')
            print(f"✅ Gắn tọa độ thành công cho {len(merged)} thành phố.")
            self.clean_data = merged.drop(columns=['match_city', 'match_country'])
            return self.clean_data
        except Exception as e:
            print(f"❌ Lỗi Merge: {e}"); return self.clean_data

    def get_processed_data(self):
        return self.clean_data if self.clean_data is not None else pd.DataFrame()