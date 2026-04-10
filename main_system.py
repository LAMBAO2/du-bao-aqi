import pandas as pd
from core.predictor import AQIPredictor
from core.source_analyzer import AQISourceAnalyzer
import sys
import os

class GlobalAQISystem:
    def __init__(self, data_file):
        print("\n" + "="*60 + "\n>>> ĐANG KHỞI ĐỘNG HỆ THỐNG ĐIỀU HÀNH...")
        try:
            self.db = pd.read_csv(data_file)
            self.predictor = AQIPredictor(api_key="53329adb6087a43f26977d5aac410d18") 
            self.analyzer = AQISourceAnalyzer()
            print(f"✅ Hệ thống sẵn sàng: {len(self.db)} thành phố.\n" + "="*60)
        except Exception as e:
            print(f"❌ Lỗi: {e}"); sys.exit()

    def _normalize(self, text):
        return str(text).lower().strip().replace(" city", "").replace("viet nam", "vietnam")

    def find_city(self, city_name):
        query = self._normalize(city_name)
        temp_db = self.db.copy()
        temp_db['search_city'] = temp_db['City'].apply(self._normalize)
        
        # 1. Khớp hoàn toàn
        match = temp_db[temp_db['search_city'] == query]
        
        # 2. Gợi ý nếu không khớp
        if match.empty:
            suggestions = temp_db[temp_db['search_city'].str.contains(query, na=False)]
            if not suggestions.empty:
                names = suggestions['City'].unique()[:3]
                print(f"💡 Không thấy '{city_name}', ý bạn là: {', '.join(names)}?")
            return None
        return match.iloc[0].to_dict()

    def run(self):
        while True:
            user_input = input("\n🌍 Nhập tên thành phố (hoặc 'exit'): ").strip()
            if user_input.lower() == 'exit': break
            
            city_info = self.find_city(user_input)
            if not city_info: continue

            print(f"\n📍 {city_info['City']} | AI Phân tích: {city_info['source_type']}")
            live = self.predictor.fetch_live_aqi(city_info['lat'], city_info['lng'])
            current_aqi = int(self.predictor.convert_pm25_to_aqi(live['pm2_5']))
            
            print(f"📊 AQI HIỆN TẠI: {current_aqi}")
            advice = self.analyzer.get_expert_recommendation(city_info['source_type'])
            print(f"👨‍⚕️ LỜI KHUYÊN: {advice['desc']}\n👉 HÀNH ĐỘNG: {advice['action']}")

            print("\n🔮 DỰ BÁO 24H (mỗi 3h):")
            forecast = self.predictor.predict_next_24h(live, city_info['source_type'])
            for i, item in enumerate(forecast):
                if i % 3 == 0:
                    f_aqi = int(self.predictor.convert_pm25_to_aqi(item['predicted_aqi']))
                    print(f"   {item['hour']}: AQI {f_aqi}")

if __name__ == "__main__":
    DB = 'analyzed_global_aqi_with_geo.csv'
    if os.path.exists(DB):
        GlobalAQISystem(DB).run()
    else: print("❌ Hãy chạy 'run_analysis.py' trước!")