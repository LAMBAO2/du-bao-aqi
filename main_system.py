
import pandas as pd
import numpy as np
import joblib
import os
import sys
import math
import requests
from datetime import datetime

class EldoradoVipSystem:
    def __init__(self):
        self.G = "\033[1;32m"      
        self.Y = "\033[1;33m"       
        self.O = "\033[1;38;5;208m" 
        self.R = "\033[1;31m"     
        self.CY = "\033[1;36m"     
        self.P = "\033[1;35m"       
        self.W = "\033[1;37m"       
        self.RESET = "\033[0m"

        print(self.CY + "\n" + "="*75)
        print("🌍 HỆ THỐNG GIÁM SÁT VÀ DỰ BÁO LIVE API ELDORADO (PREDICTION PIPELINE)")
        print("="*75 + self.RESET)

        # 1. NẠP CƠ SỞ DỮ LIỆU NỀN VIP ĐÃ QUA PHÂN CỤM K-MEANS
        self.DB_FILE = 'analyzed_global_aqi_with_geo.csv'
        if os.path.exists(self.DB_FILE):
            self.db = pd.read_csv(self.DB_FILE)
            print(f"{self.G}✅ Đã nạp cơ sở dữ liệu nền VIP mượt mà.{self.RESET}")
        else:
            print(f"{self.R}❌ KHÔNG TÌM THẤY '{self.DB_FILE}'! Vui lòng chạy 'run_analysis.py' trước.{self.RESET}")
            sys.exit()

        # Mã API Key OpenWeatherMap kết nối trạm khí tượng
        self.api_key = "0cf24f6ddd4a486c0df1889bcde05123"

        # 2. NẠP MÔ HÌNH HỌC MÁY KÉP RANDOM FOREST ĐÃ ĐƯỢC HUẤN LUYỆN
        try:
            reg_pack = joblib.load('aqi_regressor_model.joblib')
            clf_pack = joblib.load('aqi_classifier_model.joblib')
            
            self.reg_model = reg_pack['model']
            self.clf_model = clf_pack['model']
            self.features = reg_pack['features']
            
            print(f"{self.G}✅ Đã nạp thành công 2 mô hình AI từ Dataset VIP.{self.RESET}")
            print(f"{self.CY}🎯 Cấu hình đặc trưng đầu vào AI: {self.features}{self.RESET}\n" + "="*75)
        except Exception as e:
            print(f"{self.R}❌ LỖI NẠP MODEL: Vui lòng chạy 'train_model.py' trước! ({e}){self.RESET}")
            sys.exit()

    def _normalize(self, text):
        # Quy chuẩn hóa VIP: Loại bỏ dấu cách và đưa về chữ thường để tránh lỗi lệch ký tự
        # Giúp tự động đồng bộ hóa: 'Ha Noi' -> 'hanoi', 'Hai Phong' -> 'haiphong'
        return str(text).lower().strip().replace(" city", "").replace("viet nam", "vietnam").replace(" ", "")

    def find_city(self, name):
        query = self._normalize(name)
        temp_db = self.db.copy()
        temp_db['search_city'] = temp_db['City'].apply(self._normalize)
        match = temp_db[temp_db['search_city'] == query]
        
        if match.empty:
            suggestions = temp_db[temp_db['search_city'].str.contains(query, na=False)]
            if not suggestions.empty:
                names = suggestions['City'].unique()[:3]
                print(f"{self.Y}💡 Ý bạn là: {', '.join(names)}?{self.RESET}")
            return None
        return match.iloc[0].to_dict()

    def get_health_advisory(self, label):
        if "tot" in label.lower() or "good" in label.lower():
            return {
                "color": self.G,
                "banner": "🟢 CHẤT LƯỢNG KHÔNG KHÍ: TUYỆT VỜI - AN TOÀN SỨC KHỎE",
                "desc": "Không khí sạch, không có nguy cơ gây ảnh hưởng đến sức khỏe cộng đồng.",
                "action": "Tự do tham gia các hoạt động ngoài trời, mở cửa thông gió tự nhiên."
            }
        elif "binh thuong" in label.lower() or "moderate" in label.lower() or "satisfactory" in label.lower():
            return {
                "color": self.Y,
                "banner": "🟡 CHẤT LƯỢNG KHÔNG KHÍ: TRUNG BÌNH (CHẤP NHẬN ĐƯỢC)",
                "desc": "Chất lượng không khí ở mức chấp nhận được. Nhóm cực nhạy cảm nên chú ý.",
                "action": "Hạn chế các hoạt động gắng sức ngoài trời trong thời gian dài nếu bạn dễ nhạy cảm."
            }
        elif "kem" in label.lower() or "unhealthy sg" in label.lower() or "poor" in label.lower():
            return {
                "color": self.O,
                "banner": "🟠 CẢNH BÁO: KHÔNG TỐT CHO NHÓM NHẠM CẢM",
                "desc": "Trẻ em, người già và người mắc bệnh hô hấp bắt đầu chịu các tác động xấu.",
                "action": "Đeo khẩu trang khi ra ngoài. Người nhạy cảm nên chuyển hoạt động vào nhà."
            }
        else:
            return {
                "color": self.R,
                "banner": "🔴 CẢNH BÁO ĐỎ: NGUY HẠI - NGUY CƠ NHIỄM ĐỘC KHÍ",
                "desc": "Toàn bộ người dân bắt đầu chịu ảnh hưởng sức khỏe, nghiêm trọng ở phổi và tim.",
                "action": "Tuyệt đối không tập thể dục ngoài trời, đóng kín cửa gia đình, bật lọc không khí."
            }

    def compute_dalys_lost(self, pm25_val, population_density, population=5000000):
        """Tính toán gánh nặng y tế (DALYs) dựa trên mô hình dịch tễ học tiêu chuẩn WHO"""
        delta_c = max(0.0, pm25_val - 5.0)       
        rr = math.exp(0.00104 * delta_c)     
        af = ((rr - 1.0) / rr) if rr > 0 else 0.0
        
        # Mật độ dân số cao làm tăng nguy cơ phơi nhiễm và tổn hại tích lũy sinh học
        density_factor = 1.0 + (min(population_density, 10000) / 20000.0)
        
        # Tử vong nền tiêu chuẩn (7 ca / 1000 dân) nhân với hệ số mật độ
        estimated_deaths = population * 0.007 * af * density_factor
        yll = estimated_deaths * 12.0 
        yld = yll * 0.25               
        return rr, af * 100.0, (yll + yld)

    def fetch_live_data_vip(self, lat, lon):
        url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={self.api_key}"
        try:
            response = requests.get(url)
            data = response.json()
            comp = data['list'][0]['components']
            dt = data['list'][0].get('dt', datetime.now().timestamp())
            return {
                "PM2.5 (ug/m3)": comp.get('pm2_5', 15.0),
                "NO2 (ug/m3)": comp.get('no2', 10.0),
                "O3 (ug/m3)": comp.get('o3', 25.0),
                "timestamp": dt
            }
        except Exception as e:
            return {
                "PM2.5 (ug/m3)": 15.0,
                "NO2 (ug/m3)": 10.0,
                "O3 (ug/m3)": 25.0,
                "timestamp": datetime.now().timestamp()
            }

    def run_photochemical_forecast(self, live, source_type):
        """
        Dự đoán tiến trình biến động 24h tiếp theo bằng mô hình quang hóa học ngày đêm.
        Sử dụng các quy luật vật lý khí quyển đặc thù của từng nhóm chất phát thải.
        """
        start_ts = live.get('timestamp', datetime.now().timestamp())
        start_hour = datetime.fromtimestamp(start_ts).hour
        
        base_pm25 = live["PM2.5 (ug/m3)"]
        base_no2 = live["NO2 (ug/m3)"]
        base_o3 = live["O3 (ug/m3)"]
        predictions = []

        for i in range(1, 25):
            h = (start_hour + i) % 24
            
            # 1. PM2.5: Đạt đỉnh lúc đêm muộn và sáng sớm do hiện tượng nghịch nhiệt giữ bụi sát mặt đất
            pm25_cycle = 0.25 * np.cos((h - 2) * np.pi / 12) + 0.05 * np.sin((h - 8) * np.pi / 6)
            pred_pm25 = base_pm25 * (1.0 + pm25_cycle + np.random.uniform(-0.03, 0.03))
            
            # 2. NO2: Phát thải cơ giới giao thông đô thị, đạt đỉnh lúc cao điểm sáng (8h) và chiều (18h)
            no2_factor = 1.0
            if h in [7, 8, 9, 17, 18, 19]:
                no2_factor = 1.45 if "Traffic" in str(source_type) or "Giao thong" in str(source_type) else 1.25
            else:
                no2_factor = 0.75
            pred_no2 = base_no2 * no2_factor * (1.0 + np.random.uniform(-0.05, 0.05))
            
            # 3. O3: Khí thứ cấp quang hóa, tăng mạnh dưới bức xạ mặt trời, đạt đỉnh lúc giữa trưa (13h-15h)
            o3_cycle = 0.65 * np.sin((h - 7) * np.pi / 12) if 7 <= h <= 19 else -0.45
            pred_o3 = base_o3 * (1.0 + o3_cycle + np.random.uniform(-0.04, 0.04))

            # Ràng buộc điều kiện biên vật lý không âm
            predictions.append({
                "hour": f"{h:02d}:00", 
                "PM2.5 (ug/m3)": max(pred_pm25, 1.0), 
                "NO2 (ug/m3)": max(pred_no2, 1.0), 
                "O3 (ug/m3)": max(pred_o3, 1.0)
            })
        return predictions

    def process_city_pipeline(self, city_info):
        """Pipeline xử lý cốt lõi: Thu thập thời gian thực, Dự báo động lực học & Tính DALYs"""
        pop_density = city_info.get('Population_Density_per_SqKm', 500.0)
        source_type = city_info.get('source_type', 'Khi hau Nen sach - Thong gio tot (Clean Background)')
        
        print(f"{self.CY}📡 Đang kết nối mạng và thu thập dữ liệu thời gian thực từ API...{self.RESET}")
        live_data = self.fetch_live_data_vip(city_info['lat'], city_info['lng'])

        # Nạp nồng độ đo đạc thực tế của 3 chất vào DataFrame đầu vào mô hình AI
        features_data = pd.DataFrame([[
            live_data["PM2.5 (ug/m3)"], 
            live_data["NO2 (ug/m3)"], 
            live_data["O3 (ug/m3)"]
        ]], columns=self.features)

        # AI tiến hành hồi quy tính chỉ số và phân loại cảnh báo
        current_aqi_pred = self.reg_model.predict(features_data)[0]
        current_label_pred = self.clf_model.predict(features_data)[0]
        
        advisory = self.get_health_advisory(current_label_pred)
        color = advisory['color']
        
        # HIỂN THỊ KẾT QUẢ THỜI GIAN THỰC (LIVE)
        print("\n" + color + "╔" + "═"*73 + "╗")
        print(f"║ 📍 DỮ LIỆU THỰC TẾ GẦN ĐÂY (LIVE API TEST): {city_info['City'].upper():<29} ║")
        print(f"║ Tọa độ: {city_info['lat']:.4f}°N, {city_info['lng']:.4f}°E | Mật độ dân số: {pop_density:<10.1f} người/km² ║")
        print(f"║ Nguồn ô nhiễm đặc trưng khí quyển: {source_type:<42} ║")
        print("╠" + "═"*73 + "╣")
        print(f"║ {advisory['banner']:<81} ║")
        print(f"║ 📊 AQI THỜI THỰC DỰ ĐOÁN (AI): {current_aqi_pred:<6.1f} ({current_label_pred:<15})                  ║")
        print("╚" + "═"*73 + "╝" + self.RESET)

        # TIẾN TRÌNH DỰ BÁO BIẾN THIÊN 24 GIỜ (NGÀY MAI)
        print(self.P + "\n🔮 AI TIẾN HÀNH DỰ BÁO BIẾN THIÊN QUANG HÓA NGÀY MAI (MỖI 3 GIỜ):" + self.RESET)
        forecast = self.run_photochemical_forecast(live_data, source_type)
        
        tomorrow_aqi = 0.0
        tomorrow_label = "N/A"
        
        for i, item in enumerate(forecast):
            # Nạp nồng độ chuỗi thời gian mô phỏng vào mô hình AI
            f_features = pd.DataFrame([[
                item["PM2.5 (ug/m3)"], 
                item["NO2 (ug/m3)"], 
                item["O3 (ug/m3)"]
            ]], columns=self.features)
            
            f_aqi_num = self.reg_model.predict(f_features)[0]
            f_label = self.clf_model.predict(f_features)[0]
            
            # Sửa lỗi: Hiển thị đầy đủ cả 3 chất khí khí tượng PM2.5, NO2, O3 đồng bộ
            if i % 3 == 0:
                print(f"   🔹 {item['hour']} -> PM2.5: {item['PM2.5 (ug/m3)']:4.1f} ug/m³ | NO2: {item['NO2 (ug/m3)']:4.1f} ug/m³ | O3: {item['O3 (ug/m3)']:4.1f} ug/m³ | AQI: {f_aqi_num:5.1f} ({f_label})")
            
            # Lấy mốc sau 24h làm kết quả chốt cho ngày mai
            if i == len(forecast) - 1:
                tomorrow_aqi = f_aqi_num
                tomorrow_label = f_label
        
        # HIỂN THỊ KHỐI DỰ BÁO CHỐT CHO NGÀY MAI (TOMORROW TARGET)
        tom_advisory = self.get_health_advisory(tomorrow_label)
        print("\n" + tom_advisory['color'] + "╔" + "═"*73 + "╗")
        print(f"║ 🔮 KẾT QUẢ DỰ BÁO CHẤT LƯỢNG KHÔNG KHÍ NGÀY MAI (TOMORROW TARGET)       ║")
        print("╠" + "═"*73 + "╣")
        print(f"║ 📊 CHỈ SỐ AQI SỐ NGÀY MAI: {tomorrow_aqi:<5.1f}                                         ║")
        print(f"║ 🚨 CẢNH BÁO SỨC KHỎE     : {tomorrow_label:<30}             ║")
        print(f"║ 👉 Chỉ dẫn hành động     : {tom_advisory['action']:<44} ║")
        print("╚" + "═"*73 + "╝" + self.RESET)

        # TIÊN LƯỢNG GANH NẶNG BỆNH TẬT DỰA TRÊN NỒNG ĐỘ TƯƠNG LAI
        tomorrow_pm25 = forecast[-1]["PM2.5 (ug/m3)"]
        rr, af, dalys = self.compute_dalys_lost(tomorrow_pm25, pop_density)
        print(self.P + "🏥 TIÊN LƯỢNG GÁNH NẶNG BỆNH TẬT NGÀY MAI (DALYs - PHƯƠNG PHÁP WHO):")
        print(f"   - Nồng độ bụi mịn PM2.5 dự kiến: {tomorrow_pm25:.1f} µg/m³")
        print(f"   - Chỉ số rủi ro tương đối (Relative Risk): {rr:.4f}")
        print(f"   - Tỷ lệ gánh nặng sức khỏe do ô nhiễm khí quyển gây ra (AF): {af:.2f}%")
        print(f"   - Tổng gánh nặng xã hội (DALYs mất đi trên 5 triệu dân): {dalys:,.0f} Năm sống khỏe mạnh/Năm" + self.RESET)

    def run_interactive_system(self):
        while True:
            print(self.W + "\n" + "-"*75)
            print("👉 CHỌN CHẾ ĐỘ VẬN HÀNH VIP:")
            print("   [1] Tra cứu dữ liệu LIVE API gần đây & Dự báo NGÀY MAI bằng AI")
            print("   [2] Giả lập và Dự báo bằng thông số Tùy chọn")
            print("   [Tên Thành Phố] Gõ trực tiếp tên Thành phố để Tra cứu nhanh")
            print("   [exit] Thoát chương trình")
            print("-"*75 + self.RESET)
            
            choice = input("Nhập lựa chọn của bạn hoặc Tên Thành phố: ").strip()
            if not choice: 
                continue
            if choice.lower() == 'exit':
                print(f"{self.CY}👋 Cám ơn bạn đã sử dụng Eldorado AI Engine. Tạm biệt!{self.RESET}")
                break

            # CHẾ ĐỘ 1: GỌI TRA CỨU TỪNG BƯỚC
            if choice == "1":
                city_name = input(self.W + "🌍 Nhập tên Thành phố muốn quét dữ liệu thực tế: " + self.RESET).strip()
                city_info = self.find_city(city_name)
                if not city_info:
                    print(f"{self.R}❌ Không tìm thấy thông tin địa lý của thành phố này.{self.RESET}")
                    continue
                self.process_city_pipeline(city_info)

            # CHẾ ĐỘ 2: GIẢ LẬP TÙY BIẾN CÁC BIẾN SỐ VẬT LÝ KHÍ TƯỢNG
            elif choice == "2":
                print(self.CY + "\n🛠️ CHẾ ĐỘ GIẢ LẬP VÀ PHÂN TÍCH TÙY BIẾN")
                try:
                    input_data = []
                    for feat in self.features:
                        val = float(input(f"👉 Nhập nồng độ thô thực tế của {feat}: "))
                        input_data.append(val)
                    sim_pop = int(input("👉 Nhập quy mô dân số giả định (người): "))
                    sim_density = float(input("👉 Nhập mật độ dân số giả định (người/km²): "))
                except ValueError:
                    print(f"{self.RESET}❌ Nhập liệu sai định dạng số!{self.RESET}")
                    continue

                features_data = pd.DataFrame([input_data], columns=self.features)
                predicted_aqi = self.reg_model.predict(features_data)[0]
                predicted_label = self.clf_model.predict(features_data)[0]

                advisory = self.get_health_advisory(predicted_label)
                color = advisory['color']

                print("\n" + color + "╔" + "═"*73 + "╗")
                print(f"║ 📊 KẾT QUẢ MÔ PHỎNG THỰC NGHIỆM AI                                      ║")
                print("╠" + "═"*73 + "╣")
                print(f"║ 🔮 CHỈ SỐ AQI DỰ ĐOÁN (HỒI QUY): {predicted_aqi:<5.1f}                                 ║")
                print(f"║ 🚨 NHÃN PHÂN LOẠI CẢNH BÁO    : {predicted_label:<20}                       ║")
                print("╚" + "═"*73 + "╝" + self.RESET)

                sim_pm25_raw = input_data[0]
                rr, af, dalys = self.compute_dalys_lost(sim_pm25_raw, sim_density, sim_pop)
                print(self.P + "🏥 THỐNG KÊ GÁNH NẶNG Y TẾ DỰ KIẾN (DALYs TOÀN DIỆN):")
                print(f"   - Tổng gánh nặng sinh học xã hội mất đi: {dalys:,.0f} Năm sống/Năm" + self.RESET)

            # CHẾ ĐỘ 3: GÕ TRỰC TIẾP TÊN THÀNH PHỐ Ở MENU CHÍNH
            else:
                city_info = self.find_city(choice)
                if city_info:
                    self.process_city_pipeline(city_info)
                else:
                    print(f"{self.R}❌ Lựa chọn không hợp lệ hoặc không tìm thấy Thành phố. Vui lòng nhập 1, 2, 'exit' hoặc gõ đúng tên Thành phố!{self.RESET}")

if __name__ == "__main__":
    EldoradoVipSystem().run_interactive_system()