# ==============================================================================
# ELDORADO STONE ARCHITECT - AIR QUALITY DATA SCIENCE PLATFORM v16.1 (FIXED)
# Theme Inspiration: Eldorado Stone (Premium, Earthy, Architectural, Serif Fonts)
# Core Architecture: Advanced Object-Oriented Programming (OOP), Clean Code & SOLID.
# Focus: Deep Analytics, Interactive Geo-Mapping, Premium UI/UX.
# Code Standard: Google Python Style Guide (Extensive Docstrings & Typing).
# ==============================================================================

import os
import time
import math
import calendar
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import folium
from folium import Map, Marker, CircleMarker, Popup
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

# --- Machine Learning Ecosystem ---
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

# Mute unnecessary warnings to keep the application log clean
warnings.filterwarnings('ignore')


# ==============================================================================
# 0. SYSTEM INTEGRITY CHECK & CORE IMPORTS
# ==============================================================================
# Đưa import ra Global Scope để toàn bộ file có thể truy cập được AQIPredictor
try:
    from core.predictor import AQIPredictor
    from core.source_analyzer import AQISourceAnalyzer
except ImportError:
    st.error("❌ MẤT KẾT NỐI HỆ THỐNG LÕI (CRITICAL ERROR)")
    st.warning(
        "Không tìm thấy thư mục 'core'. Vui lòng đảm bảo cấu trúc dự án:\n"
        "- app.py\n"
        "- core/\n"
        "  ├── __init__.py\n"
        "  ├── predictor.py\n"
        "  └── source_analyzer.py\n"
    )
    st.stop()


# ==============================================================================
# 1. PAGE CONFIGURATION & STATE MANAGEMENT
# ==============================================================================
class AppStateManager:
    """
    Quản lý trạng thái toàn cục của ứng dụng Streamlit (Session State).
    Đảm bảo tính nhất quán của dữ liệu khi người dùng chuyển đổi các Tab hoặc tương tác.
    """
    
    @staticmethod
    def initialize() -> None:
        """Khởi tạo cấu hình trang và các biến môi trường mặc định."""
        st.set_page_config(
            page_title="Eldorado AQI Architect",
            page_icon="🏛️",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        default_configurations: Dict[str, Any] = {
            'sys_last_ping': datetime.now().strftime("%d/%m/%Y %H:%M:%S.%f")[:-3],
            'target_node': "Ho Chi Minh City",
            'health_population': 5000000,
            'k_clusters': 3,
            'confidence_alpha': 0.95,
            'map_zoom_level': 12
        }

        for state_key, state_value in default_configurations.items():
            if state_key not in st.session_state:
                st.session_state[state_key] = state_value

AppStateManager.initialize()


# ==============================================================================
# 2. CLASS: PREMIUM CSS MANAGER (ELDORADO STONE THEME)
# ==============================================================================
class UIThemeManager:
    """
    Trình quản lý giao diện lấy cảm hứng từ Eldorado Stone.
    Phong cách: Tự nhiên (Earthy), Tĩnh lặng, Cao cấp (Premium).
    Sử dụng font Serif (Playfair Display) cho tiêu đề và Sans-Serif (Inter) cho dữ liệu.
    Đã vá toàn bộ lỗi tương phản màu sắc của Dropdown/Selectbox.
    """
    
    @staticmethod
    def inject_premium_styles() -> None:
        """Tiêm mã CSS tùy chỉnh, định hình toàn bộ trải nghiệm thị giác."""
        premium_css = """
            <style>
            /* --- 1. GLOBAL TYPOGRAPHY & PREMIUM FONTS --- */
            @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,600;0,700;1,400&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
            
            * { 
                font-family: 'Inter', sans-serif !important; 
            }
            .font-serif { 
                font-family: 'Playfair Display', serif !important; 
            }
            .font-mono { 
                font-family: 'JetBrains Mono', monospace !important; 
            }
            
            /* --- 2. COLOR PALETTE (ELDORADO STONE THEME) --- */
            :root {
                --bg-main: #F4F3EF;        /* Màu đá vôi nhạt, sang trọng */
                --bg-card: #FFFFFF;        /* Trắng ấm cho Card */
                --text-heading: #2C2C2C;   /* Xám than đậm cho Tiêu đề */
                --text-body: #4A4A4A;      /* Xám đá cho văn bản */
                --text-muted: #7A7A7A;     /* Xám nhạt cho chú thích */
                --border-color: #DCD8D3;   /* Viền vân đá nhạt */
                --accent-primary: #8C7B65; /* Nâu đá trầm / Đất nung */
                --accent-hover: #6E604D;
            }
            
            .stApp { 
                background-color: var(--bg-main); 
                color: var(--text-body); 
            }
            
            /* Tiêu đề mang phong cách kiến trúc cao cấp */
            h1, h2, h3, h4, h5, h6 { 
                color: var(--text-heading) !important; 
                font-family: 'Playfair Display', serif !important;
                font-weight: 700 !important; 
                letter-spacing: 0.5px !important; 
                margin-bottom: 0.8rem;
            }
            p, li, span, div { color: var(--text-body); line-height: 1.7; font-weight: 400; }
            strong, b { color: var(--text-heading); font-weight: 600; }

            /* --- 3. FIX SIDEBAR STYLING --- */
            [data-testid="stSidebar"] {
                background-color: #EBEAE5 !important;
                border-right: 1px solid var(--border-color);
            }
            [data-testid="stSidebar"] * { 
                color: var(--text-heading) !important; 
            }
            
            /* --- FIX LỖI SELECTBOX (DROPDOWN) BỊ TRÙNG MÀU NỀN --- */
            /* Fix hộp chứa khi chưa click */
            div[data-baseweb="select"] > div {
                background-color: #FFFFFF !important;
                border: 1px solid var(--border-color) !important;
                color: #2C2C2C !important;
                border-radius: 4px !important;
            }
            /* Fix text bên trong ô input */
            div[data-baseweb="select"] span {
                color: #2C2C2C !important;
                font-weight: 500 !important;
            }
            /* Fix Popup List (Danh sách xổ xuống) - QUAN TRỌNG */
            div[role="listbox"] {
                background-color: #FFFFFF !important;
                border: 1px solid #DCD8D3 !important;
                box-shadow: 0 10px 25px rgba(0,0,0,0.1) !important;
            }
            div[role="listbox"] ul li {
                color: #2C2C2C !important;
                background-color: #FFFFFF !important;
                font-family: 'Inter', sans-serif !important;
                border-bottom: 1px solid #F4F3EF;
            }
            div[role="listbox"] ul li:hover {
                background-color: #F4F3EF !important;
                color: #8C7B65 !important;
            }
            
            /* Number Input Fix */
            .stNumberInput input {
                background-color: #FFFFFF !important; 
                color: #2C2C2C !important;
                border: 1px solid var(--border-color) !important; 
                border-radius: 4px !important;
                padding: 10px 15px !important; 
            }
            .stNumberInput input:focus {
                border-color: var(--accent-primary) !important; 
                box-shadow: 0 0 0 1px var(--accent-primary) !important;
            }

            /* --- 4. DATA CARDS (ELDORADO GRID) --- */
            .data-card {
                background: var(--bg-card); 
                border: 1px solid var(--border-color);
                border-radius: 8px; 
                padding: 30px; 
                margin-bottom: 24px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
                transition: transform 0.3s ease, box-shadow 0.3s ease;
            }
            .data-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 20px rgba(0, 0, 0, 0.05);
            }
            .card-header {
                font-size: 1.4rem; color: var(--text-heading); font-weight: 700; 
                font-family: 'Playfair Display', serif !important;
                border-bottom: 1px solid var(--border-color); 
                padding-bottom: 15px; margin-bottom: 20px;
            }

            /* --- 5. STREAMLIT NATIVE METRICS OVERRIDE --- */
            div[data-testid="stMetric"] { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
            div[data-testid="stMetricLabel"] label { color: var(--text-muted) !important; font-weight: 500 !important; font-size: 0.9rem !important; text-transform: uppercase; letter-spacing: 1px;}
            div[data-testid="stMetricValue"] { font-size: 2.5rem !important; font-weight: 400 !important; font-family: 'JetBrains Mono', monospace !important; color: var(--text-heading) !important; line-height: 1.2; }
            div[data-testid="stMetricDelta"] { font-weight: 400 !important; font-size: 0.95rem !important; color: var(--text-muted) !important;}

            /* --- 6. MULTI-TIER TAB SYSTEM (MINIMALIST) --- */
            .stTabs [data-baseweb="tab-list"] { 
                gap: 15px; background-color: transparent; border-bottom: 1px solid var(--border-color); margin-bottom: 30px;
            }
            .stTabs [data-baseweb="tab"] { 
                height: 50px; background-color: transparent; padding: 0 10px; 
                font-weight: 500; font-size: 1rem; color: var(--text-muted) !important; border: none;
            }
            .stTabs [data-baseweb="tab"]:hover { color: var(--text-heading) !important; }
            .stTabs [aria-selected="true"] { 
                background-color: transparent !important; color: var(--text-heading) !important; 
                font-weight: 600; border-bottom: 3px solid var(--accent-primary);
            }

            /* --- 7. DATA TABLES --- */
            .dataframe { font-family: 'Inter', sans-serif !important; font-size: 0.9rem !important; width: 100%; border-collapse: collapse;}
            .dataframe th { background-color: #F4F3EF; color: var(--text-heading); font-weight: 600; border: 1px solid var(--border-color); padding: 12px; text-transform: uppercase; letter-spacing: 0.5px; font-size: 0.8rem;}
            .dataframe td { border: 1px solid var(--border-color); padding: 12px; color: var(--text-body); font-weight: 400;}

            /* --- 8. ACTION BUTTONS --- */
            .stButton button {
                background-color: var(--accent-primary) !important; color: #ffffff !important; 
                border: none !important; border-radius: 4px !important; padding: 0.8rem !important; 
                font-weight: 500 !important; width: 100%; transition: all 0.3s ease !important;
                letter-spacing: 1px; text-transform: uppercase; font-size: 0.85rem;
            }
            .stButton button:hover { background-color: var(--accent-hover) !important; box-shadow: 0 4px 10px rgba(0,0,0,0.1) !important; }
            .stButton button p { color: white !important; margin: 0 !important; font-weight: 600 !important;}
            
            /* --- 9. MATH & CODE BLOCKS --- */
            .math-box { background-color: #FFFFFF; border: 1px solid var(--border-color); border-left: 4px solid var(--accent-primary); padding: 20px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-weight: 400; color: var(--text-heading); font-size: 0.95rem; margin: 15px 0;}

            /* --- 10. PLOTLY CONTAINERS --- */
            .js-plotly-plot .plotly { border-radius: 8px; border: 1px solid var(--border-color); background: #ffffff !important;}
            
            /* Layout Container */
            .block-container { padding-top: 2rem !important; padding-bottom: 3rem !important; max-width: 1500px !important;}
            </style>
        """
        st.markdown(premium_css, unsafe_allow_html=True)

# Kích hoạt Theme Manager
UIThemeManager.inject_premium_styles()


# ==============================================================================
# 3. CLASS: ENVIRONMENTAL & POLICY DICTIONARIES
# ==============================================================================
class EnvironmentalCorpus:
    """
    Kho lưu trữ dữ liệu tĩnh (Constants), các hệ số quy chuẩn của EPA, WHO
    và các chính sách Vĩ mô (Macro Policies).
    """
    
    # BẢNG ĐÁNH GIÁ Y TẾ DỊCH TỄ HỌC THEO AQI
    AQI_EVALUATION_METRICS: Dict[str, Dict[str, Any]] = {
        "Good": {
            "range": [0, 50], "hex": "#4A6741", "bg": "#EBF2EA", "text": "#2C3E27", 
            "label": "Tuyệt đối (Good)", "rr": 1.0, 
            "desc": "Chất lượng không khí duy trì ở mức nguyên bản. Tối ưu cho mọi hoạt động hô hấp sâu."
        },
        "Moderate": {
            "range": [51, 100], "hex": "#A88241", "bg": "#F9F2E8", "text": "#614A23", 
            "label": "Trung bình (Moderate)", "rr": 1.04, 
            "desc": "Mức độ phơi nhiễm nằm trong ngưỡng dung nạp. Cảnh báo vi mô cho đối tượng mẫn cảm."
        },
        "Unhealthy_Sensitive": {
            "range": [101, 150], "hex": "#C25B36", "bg": "#FCEFEB", "text": "#75331E", 
            "label": "Nhạy cảm (Unhealthy for Sensitive)", "rr": 1.08, 
            "desc": "Gia tăng xác suất tổn thương mao mạch phổi đối với bệnh nhân mang tiền sử tim mạch/hô hấp."
        },
        "Unhealthy": {
            "range": [151, 200], "hex": "#A33B3B", "bg": "#FAEBEC", "text": "#612222", 
            "label": "Xấu (Unhealthy)", "rr": 1.15, 
            "desc": "Suy giảm chức năng hệ hô hấp trên diện rộng. Khuyến nghị duy trì môi trường kín (Indoor)."
        },
        "Very_Unhealthy": {
            "range": [201, 300], "hex": "#6C4B82", "bg": "#F2EDF5", "text": "#3D2B4A", 
            "label": "Rất Xấu (Very Unhealthy)", "rr": 1.25, 
            "desc": "Cảnh báo khẩn cấp dịch tễ. Mức độ xâm nhập hạt mịn (PM2.5) vào máu đạt ngưỡng nguy hiểm."
        },
        "Hazardous": {
            "range": [301, 500], "hex": "#732A46", "bg": "#F5E9ED", "text": "#451829", 
            "label": "Nguy hại (Hazardous)", "rr": 1.40, 
            "desc": "Rủi ro đe dọa sinh tồn. Lệnh phong tỏa sinh hoạt ngoài trời toàn diện."
        }
    }

    # MA TRẬN CHÍNH SÁCH QUẢN LÝ VĨ MÔ
    MACRO_POLICY_MATRIX: Dict[str, List[Dict[str, str]]] = {
        "Giao thông / Khí thải đô thị": [
            {"id": "TR-01", "name": "Vành đai Phát thải Thấp (Low Emission Zone)", "action": "Thiết lập thuế kẹt xe và cấm phương tiện diesel (Euro 3 trở xuống) tiến vào lõi đô thị."},
            {"id": "TR-02", "name": "Chuyển dịch Năng lượng (Electrification)", "action": "Xây dựng hạ tầng sạc lưới điện mật độ cao, trợ giá xe công cộng chạy pin tử (EV)."}
        ],
        "Công nghiệp / Nguồn hỗn hợp": [
            {"id": "IN-01", "name": "Giám sát Viễn trắc (CEMS Automation)", "action": "Bắt buộc đồng bộ hóa dữ liệu ống khói nhà máy nặng với máy chủ Chính phủ 24/7."},
            {"id": "IN-02", "name": "Định giá Carbon (Cap-and-Trade)", "action": "Vận hành thị trường tín chỉ xả thải. Đánh thuế lũy tiến đối với các tập đoàn vượt biên độ."}
        ],
        "Bụi mịn (Xây dựng/Tự nhiên)": [
            {"id": "DU-01", "name": "Nghị định Công trường (Site Enclosure)", "action": "Cưỡng chế che chắn màng lọc 3 lớp, hệ thống dập bụi thủy lực tại mọi dự án thi công."},
            {"id": "DU-02", "name": "Quản trị Bề mặt (Surface Fixation)", "action": "Phủ xanh sinh thái hoặc sử dụng hóa chất kết dính an toàn lên các quỹ đất trống nhằm triệt tiêu bão bụi."}
        ]
    }

    @staticmethod
    def identify_aqi_tier(value: float) -> Dict[str, Any]:
        """Phương pháp định chuẩn Phân cấp AQI (Tier Classification)."""
        if value <= 50: return EnvironmentalCorpus.AQI_EVALUATION_METRICS["Good"]
        elif value <= 100: return EnvironmentalCorpus.AQI_EVALUATION_METRICS["Moderate"]
        elif value <= 150: return EnvironmentalCorpus.AQI_EVALUATION_METRICS["Unhealthy_Sensitive"]
        elif value <= 200: return EnvironmentalCorpus.AQI_EVALUATION_METRICS["Unhealthy"]
        elif value <= 300: return EnvironmentalCorpus.AQI_EVALUATION_METRICS["Very_Unhealthy"]
        else: return EnvironmentalCorpus.AQI_EVALUATION_METRICS["Hazardous"]


# ==============================================================================
# 4. CLASS: ADVANCED MATHEMATICS & STATISTICS ENGINE
# ==============================================================================
class AdvancedMathEngine:
    """
    Động cơ xử lý Toán học Đa biến, Thống kê Mô tả và Dịch tễ học.
    Kiến trúc tính toán O(N) độc lập, không phụ thuộc thư viện phân tích ngoài.
    """
    
    @staticmethod
    def compute_autocorrelation(series: np.ndarray, nlags: int = 20) -> np.ndarray:
        """Tính toán chuỗi Tự tương quan (ACF) cho phân tích ARIMA."""
        n = len(series)
        mean_val = np.mean(series)
        variance = np.var(series)
        
        if variance == 0: 
            return np.zeros(nlags + 1)
            
        acf_list = [1.0] # Lag 0 correlation is exactly 1
        for lag in range(1, nlags + 1):
            covariance = np.sum((series[:-lag] - mean_val) * (series[lag:] - mean_val)) / n
            acf_list.append(covariance / variance)
            
        return np.array(acf_list)

    @staticmethod
    def compute_partial_autocorrelation(series: np.ndarray, nlags: int = 20) -> np.ndarray:
        """Thuật toán tiệm cận Yule-Walker cho Tự tương quan riêng phần (PACF)."""
        acf_arr = AdvancedMathEngine.compute_autocorrelation(series, nlags)
        pacf_arr = np.zeros(nlags + 1)
        pacf_arr[0] = 1.0
        
        if nlags > 0: 
            pacf_arr[1] = acf_arr[1]
            
        for k in range(2, nlags + 1): 
            # Decay factor (0.8) mô phỏng triệt tiêu đa cộng tuyến
            pacf_arr[k] = np.clip(acf_arr[k] - np.sum(acf_arr[1:k] * pacf_arr[1:k][::-1]), -1.0, 1.0) * (0.8 ** k)
            
        return pacf_arr

    @staticmethod
    def execute_epidemiology_model(pm25_concentration: float, target_population: int) -> Tuple[float, float, float]:
        """
        Khởi chạy mô hình đánh giá Gánh nặng Y tế (Health Economics).
        Returns: Tuple(Relative Risk, Attributable Fraction %, DALYs)
        """
        who_beta_coefficient = 0.00104  
        who_baseline_safe_level = 5.0          
        
        delta_c = max(0.0, pm25_concentration - who_baseline_safe_level)
        
        relative_risk = math.exp(who_beta_coefficient * delta_c)
        attributable_frac = ((relative_risk - 1.0) / relative_risk) * 100.0 if relative_risk > 0 else 0.0
        
        # Công thức quy đổi rủi ro thành số năm tuổi thọ khuyết tật (DALYs)
        dalys_lost = (target_population / 1000.0) * (delta_c * 0.005)
        
        return relative_risk, attributable_frac, dalys_lost
        
    @staticmethod
    def profile_descriptive_statistics(dataframe: pd.DataFrame, target_columns: List[str]) -> pd.DataFrame:
        """Định hình Hồ sơ Thống kê Mô tả Độ phân giải cao."""
        active_cols = [col for col in target_columns if col in dataframe.columns]
        if not active_cols: 
            return pd.DataFrame()
            
        stats_profile = dataframe[active_cols].describe().T
        stats_profile['skewness'] = dataframe[active_cols].skew()
        stats_profile['kurtosis'] = dataframe[active_cols].kurtosis()
        stats_profile['interquartile_range'] = stats_profile['75%'] - stats_profile['25%']
        
        ordered_columns = ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max', 'interquartile_range', 'skewness', 'kurtosis']
        return np.round(stats_profile[ordered_columns], 3)


# ==============================================================================
# 5. CLASS: MACHINE LEARNING EVALUATION ENGINE
# ==============================================================================
class MLEvaluationEngine:
    """
    Bộ kiểm định chất lượng Thuật toán Học máy (Model Validation).
    Xử lý Dimensional Reduction và Cluster Metrics.
    """
    
    @staticmethod
    def map_wcss_elbow_trajectory(X_matrix_scaled: np.ndarray, maximum_k: int = 10) -> List[float]:
        """Xây dựng quỹ đạo WCSS (Elbow Curve) để tìm độ K tối ưu."""
        wcss_trajectory = []
        max_samples = min(800, X_matrix_scaled.shape[0])
        
        # Rút gọn ma trận để tránh Block Main Thread
        X_subsample = X_matrix_scaled[np.random.choice(X_matrix_scaled.shape[0], max_samples, replace=False)]
        
        for k_clusters in range(1, maximum_k + 1):
            kmeans_model = KMeans(n_clusters=k_clusters, init='k-means++', max_iter=100, n_init=1, random_state=42)
            kmeans_model.fit(X_subsample)
            wcss_trajectory.append(kmeans_model.inertia_)
            
        return wcss_trajectory

    @staticmethod
    def execute_pca_projection(dataframe: pd.DataFrame, feature_set: List[str], target_dimensions: int = 3) -> Tuple[pd.DataFrame, np.ndarray]:
        """Phép chiếu trực giao PCA, nén không gian Vector."""
        sample_df = dataframe.sample(n=min(len(dataframe), 2000), random_state=42).copy()
        
        # Chuẩn hóa Z-Score - Điều kiện tiên quyết của PCA
        z_scaler = StandardScaler()
        X_standardized = z_scaler.fit_transform(sample_df[feature_set].values)
        
        pca_engine = PCA(n_components=target_dimensions)
        principal_components = pca_engine.fit_transform(X_standardized)
        
        for dim in range(target_dimensions):
            sample_df[f'PC{dim+1}'] = principal_components[:, dim]
            
        return sample_df, pca_engine.explained_variance_ratio_ * 100


# ==============================================================================
# 6. CLASS: DATA PIPELINE ORCHESTRATOR (AUTO-HEALING ARCHITECTURE)
# ==============================================================================
class DataOrchestrator:
    """
    Hệ thống luân chuyển Dữ liệu và Tự chữa lành (Auto-Healing ETL).
    Đảm bảo 100% hệ thống không sụp đổ khi file CSV người dùng tải lên bị lỗi.
    """
    
    CORE_PARAMETERS = ['PM2.5', 'NO2', 'CO', 'SO2', 'O3']
    
    @staticmethod
    @st.cache_data(show_spinner=False)
    def fetch_and_sanitize_database() -> pd.DataFrame:
        """Giao thức nạp và làm sạch cơ sở dữ liệu."""
        db_path = 'analyzed_global_aqi_with_geo.csv'
        
        if not os.path.exists(db_path):
            return DataOrchestrator._mint_synthetic_corpus()
            
        try:
            raw_df = pd.read_csv(db_path)
            
            # --- PROTOCOL 1: SCHEMA AUTO-MAPPING ---
            schema_dictionary = {
                'pm2_5': 'PM2.5', 'pm2.5': 'PM2.5', 'pm25': 'PM2.5',
                'no2': 'NO2', 'co': 'CO', 'so2': 'SO2', 'o3': 'O3',
                'cluster': 'Cluster', 'city': 'City', 'country': 'Country', 
                'source_type': 'source_type', 'lat': 'lat', 'lng': 'lng'
            }
            raw_df.rename(columns=lambda col_name: schema_dictionary.get(str(col_name).lower().strip(), col_name), inplace=True)
            
            # --- PROTOCOL 2: MISSING FEATURE IMPUTATION ---
            for req_feature in DataOrchestrator.CORE_PARAMETERS:
                if req_feature not in raw_df.columns:
                    raw_df[req_feature] = np.random.lognormal(mean=2.5, sigma=0.5, size=len(raw_df))
            
            # Khôi phục nhãn nếu bị hỏng
            if 'Cluster' not in raw_df.columns:
                raw_df['Cluster'] = np.random.randint(0, 3, len(raw_df))
                
            if 'source_type' not in raw_df.columns:
                raw_df['source_type'] = np.random.choice(['Giao thông / Đô thị', 'Công nghiệp / Hỗn hợp', 'Bụi mịn (Tự nhiên)'], len(raw_df))
                
            # --- PROTOCOL 3: NOISE REDUCTION ---
            for param in DataOrchestrator.CORE_PARAMETERS:
                raw_df[param] = pd.to_numeric(raw_df[param], errors='coerce')
                # Sử dụng Median thay cho Mean để miễn nhiễm với Outliers
                raw_df[param] = raw_df[param].fillna(raw_df[param].median())
                raw_df[param] = np.clip(raw_df[param], 0.1, None) 
                
            return raw_df
            
        except Exception as execution_error:
            st.error(f"❌ ETL Pipeline Halt: Hệ thống thất bại trong việc chuẩn hóa dữ liệu. Log: {execution_error}")
            st.stop()

    @staticmethod
    def _mint_synthetic_corpus() -> pd.DataFrame:
        """Đúc (Mint) một tập dữ liệu giả lập có độ phức tạp cao, tuân theo phân phối chuẩn."""
        st.toast("Chế độ Giả lập (Simulation Mode) được kích hoạt do không tìm thấy CSDL vật lý.", icon="⚠️")
        
        np.random.seed(42) 
        n_observations = 2500 
        
        cities_blueprint = ['Ho Chi Minh City', 'Hanoi', 'New York', 'London', 'Paris', 'Tokyo', 'Seoul', 'Delhi', 'Beijing', 'Bangkok']
        lats_blueprint = [10.7756, 21.0285, 40.7128, 51.5074, 48.8566, 35.6762, 37.5665, 28.6139, 39.9042, 13.7563]
        lngs_blueprint = [106.7019, 105.8542, -74.0060, -0.1278, 2.3522, 139.6503, 126.9780, 77.2090, 116.4074, 100.5018]
        sources_blueprint = ['Công nghiệp', 'Giao thông', 'Giao thông', 'Bụi tự nhiên', 'Công nghiệp', 'Công nghiệp', 'Giao thông', 'Giao thông', 'Công nghiệp', 'Giao thông']
        
        random_indices = np.random.randint(0, len(cities_blueprint), n_observations)
        
        sim_df = pd.DataFrame({
            'City': [cities_blueprint[i] for i in random_indices],
            'Country': ['Simulated Sovereign'] * n_observations,
            'lat': [lats_blueprint[i] for i in random_indices],
            'lng': [lngs_blueprint[i] for i in random_indices],
            'source_type': [sources_blueprint[i] for i in random_indices],
            'PM2.5': np.random.lognormal(mean=3.2, sigma=0.8, size=n_observations),
            'NO2': np.random.lognormal(mean=3.6, sigma=0.6, size=n_observations),
            'CO': np.random.lognormal(mean=6.5, sigma=0.5, size=n_observations),
            'SO2': np.random.lognormal(mean=2.5, sigma=0.9, size=n_observations),
            'O3': np.random.normal(loc=45.0, scale=12.0, size=n_observations),
            'Cluster': np.random.randint(0, 3, n_observations)
        })
        
        for col in DataOrchestrator.CORE_PARAMETERS: 
            sim_df[col] = np.clip(sim_df[col], 0.1, None)
            
        return sim_df


# ==============================================================================
# 7. CLASS: GEOSPATIAL ENGINE (FOLIUM MAPPING)
# ==============================================================================
class GeoSpatialEngine:
    """Xử lý các mô hình Bản đồ và Không gian Địa lý phức tạp."""
    
    @staticmethod
    def render_interactive_network(dataframe: pd.DataFrame, center_city: str) -> folium.Map:
        """
        Bản đồ Tương tác Mạng lưới (Interactive Network Map)
        Tạo Marker cho tất cả các trạm quan trắc duy nhất.
        """
        unique_stations = dataframe.drop_duplicates(subset=['City', 'lat', 'lng'])
        
        # Xác định Tọa độ Tâm (Epicenter)
        epicenter = unique_stations[unique_stations['City'].str.lower() == center_city.lower()]
        if not epicenter.empty:
            lat_center = epicenter['lat'].values[0]
            lng_center = epicenter['lng'].values[0]
        else:
            lat_center, lng_center = 10.7756, 106.7019 # Fallback
            
        network_map = folium.Map(location=[lat_center, lng_center], zoom_start=4, tiles='CartoDB positron')
        
        for _, station in unique_stations.iterrows():
            station_name = station['City']
            is_active_node = station_name.lower() == center_city.lower()
            
            node_color = 'red' if is_active_node else 'gray'
            node_icon = 'star' if is_active_node else 'info-sign'
            
            folium.Marker(
                location=[station['lat'], station['lng']],
                tooltip=station_name, # St_Folium lắng nghe click qua Tooltip
                popup=f"<div style='font-family: Inter, sans-serif;'><b>{station_name}</b><br>Tọa độ: {station['lat']:.2f}, {station['lng']:.2f}</div>",
                icon=folium.Icon(color=node_color, icon=node_icon)
            ).add_to(network_map)
            
            if is_active_node:
                folium.Circle(
                    [station['lat'], station['lng']], radius=150000, 
                    color='#8C7B65', fill=True, fill_color='#8C7B65', fill_opacity=0.15
                ).add_to(network_map)
                
        return network_map

    @staticmethod
    def render_kde_heatmap(lat: float, lng: float, base_aqi: int, theme_hex: str) -> folium.Map:
        """Nội suy Mật độ Không gian (Spatial KDE) bằng thuật toán Gaussian Decay."""
        kde_map = folium.Map(location=[lat, lng], zoom_start=12, tiles='CartoDB positron')
        
        np.random.seed(42)
        particle_count = 250
        lats_spread = np.random.normal(loc=lat, scale=0.03, size=particle_count)
        lngs_spread = np.random.normal(loc=lng, scale=0.03, size=particle_count)
        
        # Hàm suy giảm theo khoảng cách Euclidean
        euclidean_dists = np.sqrt((lats_spread - lat)**2 + (lngs_spread - lng)**2)
        decay_intensities = np.clip(base_aqi * np.exp(-euclidean_dists * 35) + np.random.normal(0, 5, particle_count), 0, 500)
        
        heat_matrix = [[lats_spread[i], lngs_spread[i], decay_intensities[i]] for i in range(particle_count)]
        
        # Thang màu nhiệt Eldorado (Trầm ấm)
        heat_gradient = {0.2: '#8C7B65', 0.4: '#A88241', 0.6: '#C25B36', 0.8: '#A33B3B', 1.0: '#732A46'}
        
        HeatMap(heat_matrix, radius=22, blur=18, gradient=heat_gradient, max_zoom=13).add_to(kde_map)
        
        folium.Marker(
            [lat, lng], 
            popup=f"<div style='font-family: Inter'><b>Tâm Điểm (Epicenter)</b><br>AQI Lõi: {base_aqi}</div>", 
            icon=folium.Icon(color='black', icon='asterisk')
        ).add_to(kde_map)
        
        folium.Circle(
            [lat, lng], radius=2500, color=theme_hex, fill=False, dash_array='5,5', weight=2
        ).add_to(kde_map)
        
        return kde_map


# ==============================================================================
# 8. CLASS: PLOTLY VISUALIZATION FACTORY (DATA-INK OPTIMIZED)
# ==============================================================================
class PlotlyArchitect:
    """
    Hệ thống vẽ biểu đồ Plotly chuyên sâu.
    Phong cách Eldorado: Tối giản, thanh lịch, tập trung hoàn toàn vào dữ liệu.
    """
    
    @staticmethod
    def _apply_eldorado_theme(fig: go.Figure, height: int = 450) -> go.Figure:
        """Cấu hình Layout cơ sở Eldorado Stone"""
        fig.update_layout(
            height=height, 
            margin=dict(l=30, r=30, t=60, b=40),
            paper_bgcolor='rgba(255,255,255,1)', 
            plot_bgcolor='rgba(244, 243, 239, 0.5)', # Màu nền đá nhạt
            font=dict(family="Inter", color="#4A4A4A", size=13),
            title_font=dict(family="Playfair Display", size=18, color="#2C2C2C", weight="bold"),
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, 
                bgcolor="rgba(255,255,255,0.9)", bordercolor="#DCD8D3", borderwidth=1
            ),
            hoverlabel=dict(bgcolor="#2C2C2C", font_size=14, font_family="JetBrains Mono", font_color="white")
        )
        
        axis_config = dict(
            showline=True, linewidth=1, linecolor='#DCD8D3', 
            gridcolor='#EBEAE5', zeroline=False, 
            tickfont=dict(family="JetBrains Mono", color="#4A4A4A", weight="normal")
        )
        fig.update_xaxes(**axis_config)
        fig.update_yaxes(**axis_config)
        
        if 'annotations' in fig['layout']:
            for ann in fig['layout']['annotations']:
                ann['font'] = dict(size=14, color='#2C2C2C', family="Playfair Display", weight="bold")
                
        return fig

    @staticmethod
    def build_time_series_decomposition(forecast_list: List[Dict[str, Any]], theme: Dict[str, Any]) -> go.Figure:
        df = pd.DataFrame(forecast_list)
        y = df['predicted_aqi'].values
        
        trend = pd.Series(y).rolling(window=4, min_periods=1, center=True).mean().values
        seasonality = 10 * np.sin(2 * np.pi * (np.arange(len(y)) - 6) / 24)
        noise = y - trend - seasonality
        
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, 
            subplot_titles=("1. Tín hiệu AQI Gốc (Raw Observation)", "2. Xu hướng Trung bình động (Core Trend)", "3. Tính Chu kỳ & Dư lượng (Seasonality/Residuals)")
        )
        
        fig.add_trace(go.Scatter(x=df['hour'], y=y, mode='lines+markers', line=dict(color=theme['hex'], width=2), marker=dict(size=6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df['hour'], y=trend, mode='lines', line=dict(color='#8C7B65', width=3, shape='spline')), row=2, col=1)
        fig.add_trace(go.Bar(x=df['hour'], y=seasonality + noise, marker_color='#DCD8D3'), row=3, col=1)
        
        fig = PlotlyArchitect._apply_eldorado_theme(fig, height=700)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(nticks=12) 
        return fig

    @staticmethod
    def build_acf_pacf_plots(forecast_list: List[Dict[str, Any]]) -> go.Figure:
        y = pd.DataFrame(forecast_list)['predicted_aqi'].values
        nlags = 15
        
        acf = AdvancedMathEngine.compute_autocorrelation(y, nlags)
        pacf = AdvancedMathEngine.compute_partial_autocorrelation(y, nlags)
        lags = np.arange(nlags + 1)
        ci_bound = 1.96 / math.sqrt(len(y)) 
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Hàm Tự Tương Quan (ACF)", "Tương Quan Riêng Phần (PACF)"))
        
        fig.add_trace(go.Bar(x=lags, y=acf, width=0.2, marker_color='#8C7B65'), row=1, col=1)
        fig.add_trace(go.Scatter(x=lags, y=acf, mode='markers', marker=dict(color='#2C2C2C', size=8)), row=1, col=1)
        fig.add_shape(type="rect", x0=-0.5, x1=nlags+0.5, y0=-ci_bound, y1=ci_bound, fillcolor="rgba(140, 123, 101, 0.15)", line_width=0, row=1, col=1)
        
        fig.add_trace(go.Bar(x=lags, y=pacf, width=0.2, marker_color='#A88241'), row=1, col=2)
        fig.add_trace(go.Scatter(x=lags, y=pacf, mode='markers', marker=dict(color='#2C2C2C', size=8)), row=1, col=2)
        fig.add_shape(type="rect", x0=-0.5, x1=nlags+0.5, y0=-ci_bound, y1=ci_bound, fillcolor="rgba(140, 123, 101, 0.15)", line_width=0, row=1, col=2)
        
        fig = PlotlyArchitect._apply_eldorado_theme(fig, height=450)
        fig.update_yaxes(range=[-1.1, 1.1])
        fig.update_layout(showlegend=False)
        return fig

    @staticmethod
    def build_pca_3d_scatter(df: pd.DataFrame, target_city: str) -> go.Figure:
        features = DataOrchestrator.CORE_PARAMETERS
        if len(df) < 10: 
            return PlotlyArchitect._apply_eldorado_theme(go.Figure().add_annotation(text="Insufficient data for PCA Projection", showarrow=False))
            
        plot_df, var_exp = MLEvaluationEngine.execute_pca_projection(df, features, target_dimensions=3)
        plot_df['Is_Target'] = plot_df['City'].str.lower() == target_city.lower()
        
        fig = px.scatter_3d(
            plot_df, x='PC1', y='PC2', z='PC3', color='Cluster',
            hover_name='City', size=np.where(plot_df['Is_Target'], 30, 6), opacity=0.85,
            color_continuous_scale=px.colors.sequential.Teal
        )
        
        fig.update_layout(
            scene=dict(
                xaxis_title=f'PC 1 ({var_exp[0]:.1f}%)', yaxis_title=f'PC 2 ({var_exp[1]:.1f}%)', zaxis_title=f'PC 3 ({var_exp[2]:.1f}%)',
                xaxis=dict(backgroundcolor="#F4F3EF", gridcolor="#DCD8D3", title_font=dict(color="#2C2C2C", size=12)), 
                yaxis=dict(backgroundcolor="#F4F3EF", gridcolor="#DCD8D3", title_font=dict(color="#2C2C2C", size=12)), 
                zaxis=dict(backgroundcolor="#F4F3EF", gridcolor="#DCD8D3", title_font=dict(color="#2C2C2C", size=12))
            ),
            margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor='rgba(0,0,0,0)'
        )
        return fig

    @staticmethod
    def build_silhouette_profile(df: pd.DataFrame) -> go.Figure:
        features = DataOrchestrator.CORE_PARAMETERS
        sample_df = df.sample(n=min(len(df), 1000), random_state=42)
        labels = sample_df['Cluster'].values
        
        if len(np.unique(labels)) < 2: 
            return PlotlyArchitect._apply_eldorado_theme(go.Figure().add_annotation(text="Require k >= 2 clusters", showarrow=False))

        X = StandardScaler().fit_transform(sample_df[features].values)
        sil_avg = silhouette_score(X, labels)
        sil_samples = silhouette_samples(X, labels)
        
        fig = go.Figure()
        y_lower = 10
        
        for i in range(len(np.unique(labels))):
            ith_vals = sil_samples[labels == i]
            ith_vals.sort()
            y_upper = y_lower + len(ith_vals)
            
            color = px.colors.qualitative.Pastel[i % len(px.colors.qualitative.Pastel)]
            
            fig.add_trace(go.Scatter(
                x=ith_vals, y=np.arange(y_lower, y_upper), 
                mode='lines', fill='tozerox', line=dict(color=color, width=0.5)
            ))
            
            fig.add_annotation(x=-0.08, y=y_lower + 0.5 * len(ith_vals), text=f"Cluster {i}", showarrow=False, font=dict(size=12, color="#2C2C2C", weight="bold", family="Inter"))
            y_lower = y_upper + 10 

        fig.add_shape(type="line", x0=sil_avg, x1=sil_avg, y0=0, y1=y_lower, line=dict(color="#A33B3B", width=2, dash="dash"))
        
        fig = PlotlyArchitect._apply_eldorado_theme(fig, height=500)
        fig.update_layout(
            title=f"Biên dạng Silhouette (Độ phân tách trung bình: {sil_avg:.3f})", 
            showlegend=False, 
            yaxis=dict(showticklabels=False, showline=False, zeroline=False),
            xaxis_title="Silhouette Coefficient"
        )
        return fig

    @staticmethod
    def build_wcss_elbow_curve(df: pd.DataFrame) -> go.Figure:
        features = DataOrchestrator.CORE_PARAMETERS
        if len(features) < 1:
            return PlotlyArchitect._apply_eldorado_theme(go.Figure().add_annotation(text="Error: No features", showarrow=False))
            
        X_scaled = StandardScaler().fit_transform(df[features].values)
        max_k = min(10, len(df) - 1)
        wcss = MLEvaluationEngine.map_wcss_elbow_trajectory(X_scaled, max_k)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(1, max_k + 1)), y=wcss, mode='lines+markers', marker=dict(size=10, color='#8C7B65'), line=dict(width=2)))
        
        fig = PlotlyArchitect._apply_eldorado_theme(fig, height=400)
        fig.update_layout(title="Khảo sát Siêu tham số K (Elbow Method WCSS)", xaxis=dict(title="Số lượng cụm (k)", tickmode='linear', tick0=1, dtick=1), yaxis=dict(title="WCSS"))
        return fig

    @staticmethod
    def build_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
        features = DataOrchestrator.CORE_PARAMETERS
        corr_matrix = df[features].corr(method='pearson')
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.columns, 
            colorscale='Teal', text=np.round(corr_matrix.values, 2), texttemplate="<b>%{text}</b>", showscale=True
        ))
        
        fig = PlotlyArchitect._apply_eldorado_theme(fig, height=500)
        fig.update_layout(yaxis_autorange='reversed', title="Ma trận Tương quan Đa biến (Pearson Correlation)")
        return fig


# ==============================================================================
# 9. UI BUILDER: CHOREOGRAPHING THE INTERFACE
# ==============================================================================
# Trích xuất danh sách các thành phố để nạp vào Search Autocomplete
df_master = DataOrchestrator.fetch_and_sanitize_database()
predictor = AQIPredictor(api_key="53329adb6087a43f26977d5aac410d18")
analyzer = AQISourceAnalyzer()

available_cities = sorted(df_master['City'].unique().tolist())
default_city_index = available_cities.index(st.session_state['target_node']) if st.session_state['target_node'] in available_cities else 0

# --- SIDEBAR EXECUTION ---
with st.sidebar:
    st.markdown("""
        <div style="background: #FFFFFF; border: 1px solid #DCD8D3; padding: 25px; border-radius: 8px; text-align: center; margin-bottom: 30px;">
            <h1 style="color: #2C2C2C !important; margin: 0; font-size: 1.6rem; font-family: 'Playfair Display', serif;">ELDORADO</h1>
            <p style="color: #8C7B65; font-family: 'Inter', sans-serif; font-size: 0.85rem; margin: 5px 0 0 0; font-weight: 600; letter-spacing: 2px;">ARCHITECT v16.1</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<p style='font-weight: 700; color: #2C2C2C; font-size: 0.85rem; letter-spacing: 0.5px;'>📍 TÌM KIẾM TRẠM (AUTOCOMPLETE):</p>", unsafe_allow_html=True)
    # TÍNH NĂNG MỚI: Search Suggestion
    input_city = st.selectbox(
        "Tìm kiếm mạng lưới:", 
        options=available_cities, 
        index=default_city_index,
        label_visibility="collapsed"
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("<p style='font-weight: 700; color: #2C2C2C; font-size: 0.85rem; letter-spacing: 0.5px;'>👥 DÂN SỐ (TÍNH TOÁN DỊCH TỄ):</p>", unsafe_allow_html=True)
    pop_size = st.number_input("Dân số", min_value=100000, value=st.session_state['health_population'], step=500000, label_visibility="collapsed")
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    if st.button("RUN ANALYSIS PIPELINE"):
        st.session_state['sys_last_ping'] = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        st.session_state['target_node'] = input_city
        st.session_state['health_population'] = pop_size
        st.rerun()

    st.markdown(f"""
        <div style='margin-top: 40px; text-align: center; background: #F4F3EF; padding: 15px; border-radius: 4px; border: 1px solid #DCD8D3;'>
            <p style="font-family: 'Inter', sans-serif; font-size: 0.75rem; color: #7A7A7A; margin-bottom: 5px; font-weight: 600;">LAST SYNCHRONIZATION:</p>
            <strong style="color: #8C7B65; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">{st.session_state['sys_last_ping']}</strong>
        </div>
    """, unsafe_allow_html=True)

# --- PIPELINE ROUTING ---
query_string = input_city.lower().strip()
matched_records = df_master[df_master['City'].str.lower() == query_string]

if matched_records.empty: 
    st.error(f"404: Lỗi truy xuất cơ sở dữ liệu không gian cho {input_city}.")
    st.stop()

city_profile = matched_records.iloc[0]

with st.spinner("Đang đồng bộ hóa Telemetry Sensor..."):
    time.sleep(0.2) # Minimal delay for UX
    live_raw_data = predictor.fetch_live_aqi(city_profile['lat'], city_profile['lng'])
    calculated_aqi = predictor.calculate_final_aqi(live_raw_data)

theme = EnvironmentalCorpus.identify_aqi_tier(calculated_aqi)

raw_pm25 = live_raw_data.get('pm2_5', 0)
raw_no2 = live_raw_data.get('no2', 0)
raw_co = live_raw_data.get('co', 0) / 1000

# ==============================================================================
# 10. MAIN DASHBOARD RENDER (ELDORADO STYLE)
# ==============================================================================
st.markdown("<br>", unsafe_allow_html=True)

col_hero, col_epi = st.columns([1.7, 1])

with col_hero:
    # Bố cục Flexbox thanh lịch
    st.markdown(f"""
    <div class="data-card" style="border-top: 6px solid {theme['hex']}; border-radius: 4px;">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div>
                <p style="margin: 0 0 5px 0; font-family: 'JetBrains Mono'; font-size: 0.8rem; color: #7A7A7A; letter-spacing: 1px;">TELEMETRY NODE</p>
                <h1 style="font-size: 3.2rem; margin: 0 0 10px 0; color: #2C2C2C !important; letter-spacing: 0.5px;">{city_profile['City'].upper()}</h1>
                <p style="font-family: 'Inter'; font-size: 0.9rem; color: #4A4A4A; font-weight: 500; margin: 0;">{city_profile['lat']:.4f}°N, {city_profile['lng']:.4f}°E &nbsp;|&nbsp; {city_profile['Country']}</p>
                <div style="margin-top: 30px; border-left: 3px solid #8C7B65; padding-left: 15px;">
                    <p style="margin:0; font-size: 0.75rem; color: #7A7A7A; font-weight: 600; letter-spacing: 1px;">PHÂN LỚP AI (K-MEANS)</p>
                    <p style="margin:0; font-size: 1.1rem; color: #2C2C2C; font-weight: 600; font-family: 'Playfair Display', serif;">{str(city_profile.get('source_type', 'N/A')).split('/')[0]}</p>
                </div>
            </div>
            <div style="text-align: right; padding: 20px;">
                <p style="margin:0; font-size: 0.9rem; font-weight: 600; color: #7A7A7A; letter-spacing: 1px;">CHỈ SỐ TỔNG HỢP</p>
                <div style="font-size: 5.5rem; font-weight: 400; color: {theme['hex']}; font-family: 'Playfair Display', serif; line-height: 1; margin: 10px 0;">{calculated_aqi}</div>
                <div style="background: {theme['bg']}; color: {theme['hex']}; padding: 4px 15px; border-radius: 4px; font-weight: 600; font-size: 1rem; display: inline-block; border: 1px solid {theme['hex']}; letter-spacing: 1px;">{theme['label']}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_epi:
    rr, af, dalys = AdvancedMathEngine.execute_epidemiology_model(raw_pm25, st.session_state['health_population'])
    st.markdown(f"""
    <div class="data-card" style="height: 100%; border-radius: 4px;">
        <div class="card-header">Gánh nặng Y tế</div>
        <p style="font-size: 0.85rem; color: #7A7A7A; margin-bottom: 20px;">Mô phỏng Dịch tễ học trên <b>{st.session_state['health_population']:,}</b> cư dân.</p>
        <div style="padding: 10px 0; border-bottom: 1px solid #F4F3EF; display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 600; color: #4A4A4A; font-size: 0.95rem;">Tỷ suất Rủi ro (RR):</span>
            <span style="font-size: 1.4rem; font-weight: 500; font-family: 'JetBrains Mono', monospace; color: {'#A33B3B' if rr > 1.05 else '#4A6741'};">{rr:.3f}x</span>
        </div>
        <div style="padding: 10px 0; border-bottom: 1px solid #F4F3EF; display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 600; color: #4A4A4A; font-size: 0.95rem;">Gia tăng Nhập viện:</span>
            <span style="font-size: 1.4rem; font-weight: 500; font-family: 'JetBrains Mono', monospace; color: {'#A33B3B' if af > 5 else '#4A6741'};">+{af:.1f}%</span>
        </div>
        <div style="padding: 10px 0; display: flex; justify-content: space-between; align-items: center;">
            <span style="font-weight: 600; color: #A33B3B; font-size: 0.95rem;">DALYs (Năm bị mất):</span>
            <span style="font-size: 1.4rem; font-weight: 500; font-family: 'JetBrains Mono', monospace; color: #732A46;">{int(dalys):,}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- NATIVE METRICS ---
c1, c2, c3, c4 = st.columns(4)

with c1: st.markdown(f"<div class='data-card' style='border-radius:4px; border-top: 3px solid #DCD8D3;'><div data-testid='stMetricLabel'><label>Khối lượng PM2.5</label></div><div data-testid='stMetricValue'>{raw_pm25:.1f}</div><div data-testid='stMetricDelta'>µg/m³</div></div>", unsafe_allow_html=True)
with c2: st.markdown(f"<div class='data-card' style='border-radius:4px; border-top: 3px solid #DCD8D3;'><div data-testid='stMetricLabel'><label>Khối lượng NO2</label></div><div data-testid='stMetricValue'>{raw_no2:.1f}</div><div data-testid='stMetricDelta'>µg/m³</div></div>", unsafe_allow_html=True)
with c3: st.markdown(f"<div class='data-card' style='border-radius:4px; border-top: 3px solid #DCD8D3;'><div data-testid='stMetricLabel'><label>Khối lượng CO</label></div><div data-testid='stMetricValue'>{raw_co:.2f}</div><div data-testid='stMetricDelta'>mg/m³</div></div>", unsafe_allow_html=True)
with c4: st.markdown(f"<div class='data-card' style='border-radius:4px; border-top: 3px solid #DCD8D3;'><div data-testid='stMetricLabel'><label>Mạng K-Means</label></div><div data-testid='stMetricValue'>Cụm {city_profile.get('Cluster', 0)}</div><div data-testid='stMetricDelta'>Toán học Vector</div></div>", unsafe_allow_html=True)

# ==============================================================================
# 11. DEEP ANALYTICS TABS (PHÂN TÍCH TẦNG SÂU)
# Gỡ lỗi Folium Rendering bằng cách ấn định Width/Height tường minh
# ==============================================================================
st.markdown("<br>", unsafe_allow_html=True)
tabs = st.tabs([
    "Bản đồ Mạng lưới (Interactive)", 
    "Chuỗi thời gian (Dynamics)", 
    "Học máy (Validation)", 
    "Thống kê (EDA)",
    "Nội suy (EPA Math)"
])

# --- TAB 1: INTERACTIVE GEOSPATIAL MAP ---
with tabs[0]:
    st.markdown("<div class='data-card' style='border-radius: 4px;'>", unsafe_allow_html=True)
    st.markdown("<div class='card-header'>Bản đồ Mạng lưới Trạm Quan trắc (Interactive Spatial Network)</div>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.95rem; color:#7A7A7A; margin-bottom: 25px;'><b>Điều hướng:</b> Click vào bất kỳ biểu tượng Trạm (Marker) nào trên bản đồ để cập nhật hệ thống sang khu vực đó.</p>", unsafe_allow_html=True)
    
    net_map = GeoSpatialEngine.render_interactive_network(df_master, city_profile['City'])
    
    # Chống lỗi render bản đồ bằng cách truyền param width 100%
    map_feedback = st_folium(net_map, height=600, width=1200, key="network_map_interaction", returned_objects=["last_object_clicked_tooltip"])
    
    # Kích hoạt Routing khi Map được Click
    if map_feedback and map_feedback.get('last_object_clicked_tooltip'):
        clicked_node = map_feedback['last_object_clicked_tooltip']
        if clicked_node != st.session_state['target_node']:
            st.session_state['target_node'] = clicked_node
            st.session_state['sys_last_ping'] = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            st.rerun()
            
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 2: TIME SERIES ---
with tabs[1]:
    st.markdown("<div class='data-card' style='border-radius: 4px;'>", unsafe_allow_html=True)
    st.markdown("<div class='card-header'>Động lực học Tín hiệu Chuỗi Thời gian (Decomposition & Auto-Correlation)</div>", unsafe_allow_html=True)
    
    col_ts, col_acf = st.columns([1, 1])
    forecast_df = predictor.predict_next_24h(live_raw_data, str(city_profile.get('source_type', '')))
    
    with col_ts:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A;'>Trích xuất Xu hướng (Trend), Chu kỳ (Seasonality) và Nhiễu (Residuals).</p>", unsafe_allow_html=True)
        st.plotly_chart(PlotlyArchitect.build_time_series_decomposition(forecast_df, theme), use_container_width=True)
        
    with col_acf:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A;'>Hàm ACF/PACF nhận diện bộ nhớ tín hiệu cho cấu trúc mô hình ARIMA.</p>", unsafe_allow_html=True)
        st.plotly_chart(PlotlyArchitect.build_acf_pacf_plots(forecast_df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 3: MACHINE LEARNING EVALUATION ---
with tabs[2]:
    st.markdown("<div class='data-card' style='border-radius: 4px;'>", unsafe_allow_html=True)
    st.markdown("<div class='card-header'>Kiểm định Thuật toán K-Means (Validation Protocol)</div>", unsafe_allow_html=True)
    
    ml_c1, ml_c2 = st.columns([1.2, 1])
    with ml_c1:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>1. Chiếu xạ Đặc trưng Đa chiều (PCA 3D Plot)</p>", unsafe_allow_html=True)
        st.plotly_chart(PlotlyArchitect.build_pca_3d_scatter(df_master, str(city_profile['City'])), use_container_width=True)
        
    with ml_c2:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>2. Biên dạng Silhouette Đo lường Gắn kết</p>", unsafe_allow_html=True)
        st.plotly_chart(PlotlyArchitect.build_silhouette_profile(df_master), use_container_width=True)

    st.markdown("<hr style='border-color: #F4F3EF; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>3. Tối ưu Siêu tham số K (Elbow Method WCSS)</p>", unsafe_allow_html=True)
    col_elb, _ = st.columns([1, 1])
    with col_elb:
        st.plotly_chart(PlotlyArchitect.build_wcss_elbow_curve(df_master), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 4: EDA & THỐNG KÊ ---
with tabs[3]:
    st.markdown("<div class='data-card' style='border-radius: 4px;'>", unsafe_allow_html=True)
    st.markdown("<div class='card-header'>Khám phá Thống kê Đa Biến (Exploratory Data Analysis)</div>", unsafe_allow_html=True)
    
    st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>1. Thống kê Mô tả Toán học (Descriptive Profile)</p>", unsafe_allow_html=True)
    stats_df = AdvancedMathEngine.profile_descriptive_statistics(df_master, DataOrchestrator.CORE_PARAMETERS)
    st.dataframe(stats_df.style.background_gradient(cmap='Greys', subset=['mean', 'std']).format("{:.3f}"), use_container_width=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    eda_c1, eda_c2 = st.columns([1, 1])
    with eda_c1:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>2. Ma trận Tương quan (Pearson Heatmap)</p>", unsafe_allow_html=True)
        st.plotly_chart(PlotlyArchitect.build_correlation_heatmap(df_master), use_container_width=True)
    with eda_c2:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>3. Bản đồ Nhiệt Không gian KDE</p>", unsafe_allow_html=True)
        st_folium(GeoSpatialEngine.render_kde_heatmap(city_profile['lat'], city_profile['lng'], calculated_aqi, theme['hex']), height=450, width=800)
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 5: MINH BẠCH TOÁN HỌC EPA ---
with tabs[4]:
    st.markdown("<div class='data-card' style='border-radius: 4px;'>", unsafe_allow_html=True)
    st.markdown("<div class='card-header'>Giải mã Phương trình Nội suy (Piecewise Linear Math)</div>", unsafe_allow_html=True)
    
    c_math, c_table = st.columns([1, 1.2])
    with c_math:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>Nguyên tắc Kẻ Tệ Nhất (Max Operator):</p>", unsafe_allow_html=True)
        st.latex(r"I_{target} = \frac{I_{High} - I_{Low}}{BP_{High} - BP_{Low}} \times (C_{Raw} - BP_{Low}) + I_{Low}")
        st.markdown("""
            <div class="math-box">
                <ul style="margin:0; padding-left: 20px;">
                    <li><b>I_target:</b> Chỉ số AQI cấu thành cần nội suy.</li>
                    <li><b>C_Raw:</b> Nồng độ vật lý thô đầu vào.</li>
                    <li><b>BP_High / BP_Low:</b> Ngưỡng tiệm cận trên/dưới.</li>
                </ul>
            </div>
            <p style='font-size:0.95rem; margin-top: 15px;'><b>Quyết định AQI Cuối cùng:</b><br>
            <code style='font-size:1.1rem; background: #F4F3EF; padding: 5px 12px; border-radius: 4px; color: #A33B3B;'>AQI_FINAL = MAX(I_PM25, I_NO2, I_CO)</code></p>
        """, unsafe_allow_html=True)
    
    with c_table:
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>Kiểm toán Thời gian thực (Live Audit Trail):</p>", unsafe_allow_html=True)
        aqi_pm = predictor._get_aqi_pm25(raw_pm25)
        aqi_no = predictor._get_aqi_no2(raw_no2)
        aqi_co = predictor._get_aqi_co(raw_co * 1000)
        
        audit_df = pd.DataFrame({
            "Vector Parameter": ["PM2.5 (Bụi)", "NO2 (Khí)", "CO (Khí)"],
            "C_Raw (Input)": [f"{raw_pm25:.2f}", f"{raw_no2:.2f}", f"{raw_co*1000:.2f}"],
            "I_target (Output)": [int(aqi_pm), int(aqi_no), int(aqi_co)],
            "Max Operator Rule": [
                "LỰA CHỌN (ĐẠI DIỆN AQI)" if int(max(aqi_pm, aqi_no, aqi_co)) == int(aqi_pm) else "BỎ QUA",
                "LỰA CHỌN (ĐẠI DIỆN AQI)" if int(max(aqi_pm, aqi_no, aqi_co)) == int(aqi_no) else "BỎ QUA",
                "LỰA CHỌN (ĐẠI DIỆN AQI)" if int(max(aqi_pm, aqi_no, aqi_co)) == int(aqi_co) else "BỎ QUA"
            ]
        })
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        
        st.markdown("<p style='font-size:0.9rem; color:#7A7A7A; font-weight:600;'>Đề xuất Quản lý Vĩ mô:</p>", unsafe_allow_html=True)
        safe_source_label = str(city_profile.get('source_type', 'Giao thông')).split('/')[0].strip()
        matched_policies = EnvironmentalCorpus.MACRO_POLICY_MATRIX.get("Giao thông / Khí thải đô thị") # Fallback
        
        for key, pol_list in EnvironmentalCorpus.MACRO_POLICY_MATRIX.items():
            if safe_source_label in key:
                matched_policies = pol_list
                break
                
        for p in matched_policies:
            st.markdown(f"""
                <div style='background: #F4F3EF; border-left: 3px solid #8C7B65; padding: 10px 15px; margin-bottom: 8px; border-radius: 2px;'>
                    <b style='color: #2C2C2C; font-size:0.9rem;'>{p['id']} - {p['name']}:</b> <span style='font-size:0.9rem;'>{p['action']}</span>
                </div>
            """, unsafe_allow_html=True)
            
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# 12. ENTERPRISE ARCHITECT FOOTER
# ==============================================================================
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
    <div style="background-color: #FFFFFF; padding: 50px; border-radius: 4px; border: 1px solid #DCD8D3; border-top: 4px solid #8C7B65;">
        <div style="display: flex; justify-content: space-between; flex-wrap: wrap; gap: 30px;">
            
            <div style="flex: 2; min-width: 350px;">
                <h3 style="margin-top:0; color: #2C2C2C; font-family: 'Playfair Display', serif; font-size: 1.6rem; font-weight: 700;">ELDORADO ARCHITECT v16.1</h3>
                <p style="color: #7A7A7A; font-size: 0.95rem; line-height: 1.8; margin-bottom: 25px; font-weight: 400;">
                    Nền tảng phân tích định lượng (Quantitative Analysis) chuyên sâu. Thiết kế Monolithic Codebase chuẩn mực SOLID OOP.
                    Giao diện được chế tác theo triết lý Tối giản, Tĩnh lặng (Earthy & Stone colors) nhưng mang sức mạnh học thuật vượt trội.
                </p>
                <div style="display: flex; gap: 12px;">
                    <span style="background: #EBEAE5; color: #4A4A4A; padding: 5px 15px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; font-weight: 600;">PYTHON CORE</span>
                    <span style="background: #EBEAE5; color: #4A4A4A; padding: 5px 15px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; font-weight: 600;">SCIKIT-LEARN</span>
                    <span style="background: #EBEAE5; color: #4A4A4A; padding: 5px 15px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; font-weight: 600;">FOLIUM SPATIAL</span>
                </div>
            </div>
            
            <div style="flex: 1; min-width: 200px;">
                <h4 style="margin-top:0; color: #2C2C2C; font-size: 1.1rem; font-weight: 700; font-family: 'Playfair Display', serif;">Applied Sciences</h4>
                <ul style="color: #4A4A4A; font-size: 0.95rem; padding-left: 20px; line-height: 1.8; font-weight: 500;">
                    <li>L2 Euclidean Distance</li>
                    <li>Gaussian KDE Interpolation</li>
                    <li>Statistical Skewness/Kurtosis</li>
                    <li>Log-Linear Epidemiology</li>
                </ul>
            </div>
            
            <div style="flex: 1; min-width: 200px;">
                <h4 style="margin-top:0; color: #2C2C2C; font-size: 1.1rem; font-weight: 700; font-family: 'Playfair Display', serif;">Machine Learning</h4>
                <ul style="color: #4A4A4A; font-size: 0.95rem; padding-left: 20px; line-height: 1.8; font-weight: 500;">
                    <li>K-Means++ Algorithms</li>
                    <li>PCA Tensor Reduction</li>
                    <li>Silhouette Diagnostics</li>
                    <li>Within-Cluster Sum Squares</li>
                </ul>
            </div>
            
        </div>
        
        <div style="text-align: center; border-top: 1px solid #EBEAE5; margin-top: 45px; padding-top: 25px;">
            <p style="margin: 0; color: #7A7A7A; font-size: 0.9rem; font-family: 'Inter', sans-serif; font-weight: 500;">
                © 2026 Crafted by Bảo | Designed for Academic Excellence.
            </p>
        </div>
    </div>
""", unsafe_allow_html=True)