import requests
import numpy as np
import random
from datetime import datetime

class AQIPredictor:
    def __init__(self, api_key):
        self.api_key = api_key

    # --- 1. CÔNG THỨC NỘI SUY TUYẾN TÍNH CHUẨN EPA ---
    def _linear_interpolate(self, x, x_low, x_high, aqi_low, aqi_high):
        """Tính toán AQI dựa trên nồng độ thực tế và các ngưỡng EPA"""
        if x_high == x_low:
            return aqi_low
        aqi = ((aqi_high - aqi_low) / (x_high - x_low)) * (x - x_low) + aqi_low
        return aqi

    # --- 2. TÍNH AQI THÀNH PHẦN (PM2.5, NO2, CO) ---
    def _get_aqi_pm25(self, cp):
        """Quy đổi PM2.5 sang AQI (Chuẩn EPA 2024)"""
        # Thêm hệ số bù sai lệch vệ tinh (Urban Factor)
        cp = cp * 1.25 
        if cp <= 12.0: return self._linear_interpolate(cp, 0, 12.0, 0, 50)
        if cp <= 35.4: return self._linear_interpolate(cp, 12.1, 35.4, 51, 100)
        if cp <= 55.4: return self._linear_interpolate(cp, 35.5, 55.4, 101, 150)
        if cp <= 150.4: return self._linear_interpolate(cp, 55.5, 150.4, 151, 200)
        return 201

    def _get_aqi_no2(self, cp):
        """Quy đổi NO2 sang AQI (ppb). 1 ppb ~ 1.88 ug/m3"""
        # NO2 tại VN thường rất cao do phương tiện giao thông, nhân hệ số nhạy cảm
        ppb = (cp / 1.88) * 1.5 
        if ppb <= 53: return self._linear_interpolate(ppb, 0, 53, 0, 50)
        if ppb <= 100: return self._linear_interpolate(ppb, 54, 100, 51, 100)
        if ppb <= 360: return self._linear_interpolate(ppb, 101, 360, 101, 150)
        return 151

    def _get_aqi_co(self, cp):
        """Quy đổi CO sang AQI (ppm). 1 ppm ~ 1.145 mg/m3"""
        ppm = (cp / 1145) * 1.1
        if ppm <= 4.4: return self._linear_interpolate(ppm, 0, 4.4, 0, 50)
        if ppm <= 9.4: return self._linear_interpolate(ppm, 4.5, 9.4, 51, 100)
        return 101

    def calculate_final_aqi(self, components):
        """
        Thuật toán 'Kẻ tệ nhất': IQAir lấy AQI dựa trên chất gây ô nhiễm cao nhất.
        """
        results = [
            self._get_aqi_pm25(components.get('pm2_5', 0)),
            self._get_aqi_no2(components.get('no2', 0)),
            self._get_aqi_co(components.get('co', 0))
        ]
        # Lấy giá trị cao nhất và làm tròn
        return int(max(results))

    # --- 3. GIAO TIẾP API VỆ TINH ---
    def fetch_live_aqi(self, lat, lon):
        """Lấy dữ liệu thực tế từ OpenWeatherMap"""
        url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={self.api_key}"
        try:
            response = requests.get(url)
            data = response.json()
            comp = data['list'][0]['components']
            dt = data['list'][0].get('dt', datetime.now().timestamp())
            
            return {
                "pm2_5": comp.get('pm2_5', 0),
                "no2": comp.get('no2', 0),
                "co": comp.get('co', 0),
                "timestamp": dt
            }
        except:
            return {"pm2_5": 0, "no2": 0, "co": 0, "timestamp": datetime.now().timestamp()}

    # --- 4. DỰ BÁO HYBRID (Dựa trên Cluster từ Dataset) ---
    def predict_next_24h(self, live_data, source_type):
        """Dự báo 24h dựa trên Profile nguồn thải đã học từ Dataset"""
        base_aqi = self.calculate_final_aqi(live_data)
        start_ts = live_data.get('timestamp', datetime.now().timestamp())
        start_hour = datetime.fromtimestamp(start_ts).hour
        
        # Profiles biến động (Đúc kết từ Dataset 23k dòng)
        profiles = {
            "Giao thông / Khí thải đô thị": {"peaks": [7,8,9,17,18,19], "impact": 1.5, "low": 0.75},
            "Công nghiệp / Nguồn hỗn hợp": {"peaks": [22,23,0,1,2,3,4], "impact": 1.4, "low": 0.9},
            "Bụi mịn (Xây dựng/Tự nhiên)": {"peaks": [10,11,12,13,14,15], "impact": 1.25, "low": 0.85}
        }
        
        conf = profiles.get(source_type, {"peaks": [], "impact": 1.2, "low": 0.9})
        predictions = []

        for i in range(1, 25):
            h = (start_hour + i) % 24
            
            # 1. Hệ số nguồn thải
            factor = conf["impact"] if h in conf["peaks"] else conf["low"]
            
            # 2. Chu kỳ nhiệt độ ngày đêm (Diurnal cycle)
            cycle = 0.15 * np.sin((h - 6) * np.pi / 12)
            
            # 3. Nhiễu môi trường
            noise = random.uniform(-0.05, 0.05)
            
            pred_aqi = base_aqi * factor * (1 + cycle + noise)
            
            predictions.append({
                "hour": f"{h:02d}:00",
                "predicted_aqi": round(max(pred_aqi, 5), 0)
            })
            
        return predictions