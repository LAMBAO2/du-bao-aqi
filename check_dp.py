import pandas as pd

df = pd.read_csv('analyzed_global_aqi_with_geo.csv')

# Lọc các thành phố thuộc Vietnam
vn_cities = df[df['Country'].str.contains('Viet', case=False, na=False)]

print("--- DANH SÁCH THÀNH PHỐ VIỆT NAM TRONG DATABASE ---")
if vn_cities.empty:
    print("❌ Không tìm thấy thành phố nào của Việt Nam khớp tọa độ!")
    print("Gợi ý: Có thể do file AQI ghi 'Viet Nam' còn file tọa độ ghi 'Vietnam'.")
else:
    print(vn_cities[['City', 'Country']].unique())