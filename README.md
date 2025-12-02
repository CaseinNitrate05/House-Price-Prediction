# 🏠 House Price Prediction Dashboard

This project is an interactive **House Price Prediction Web App** built using **Streamlit**.  
It uses a **stacked ensemble machine learning model** (Random Forest, XGBoost, LightGBM, CatBoost, Ridge Regression) combined with **location-based features** to estimate house prices based on:

- Map-selected latitude & longitude  
- House structural details  
- Amenities & surroundings  
- Engineered access features  

---

## 🌐 Live Demo (Deployed App)

👉 **Try the app here:**  
**https://bx6qzrmvjdanjuroh9mnmt.streamlit.app/**

> Replace the link above with your actual deployed URL.

---

## 🚀 Features

### ✔ Interactive Map
- Click anywhere on the map to select location  
- Search by area, city, or landmark  
- Reverse geocoding to show readable address  

### ✔ Input Sidebar
Users can enter:
- Construction year  
- Bedrooms, living rooms, kitchens, bathrooms  
- Nearby amenities (schools, hospitals, retail, restaurants)

### ✔ ML-powered Price Prediction
- Stacked & blended ML models  
- Uses multi-source fused features  
- High prediction accuracy (R² ≈ 0.90+)  

### ✔ Clean and Modern UI
Designed using Streamlit, Folium, and custom headings for readability.

---

## 🛠️ Technologies Used

### **Frontend / UI**
- Streamlit  
- Folium (interactive map)  

### **Machine Learning**
- Scikit-learn  
- XGBoost  
- LightGBM  
- CatBoost  
- Joblib (model bundling)

### **Data Tools**
- Pandas, Numpy  
- Geopy (reverse geocoding)

---

## 📁 Project Structure

house-price-streamlit/
│
├── app.py # Streamlit app
├── house_price_bundle.joblib # ML model bundle (tracked with Git LFS)
└── requirements.txt # Dependencies

---

## 🔧 Setup Instructions (Run Locally)

### 1️⃣ Clone this repository
```bash
git clone https://github.com/yourusername/house-price-streamlit.git
cd house-price-streamlit
```
#### 2️⃣ Install dependencies
``` bash
pip install -r requirements.txt
``` 
### 3️⃣ Run the app
```bash
streamlit run app.py
```

## 🧠 Model Information

The model is trained using:

- Random Forest
- XGBoost
- LightGBM
- Ridge Regression
- CatBoost

A custom stacking + weighted blending technique is used to achieve high accuracy on real estate pricing.

The final model is bundled in:
house_price_bundle.joblib
