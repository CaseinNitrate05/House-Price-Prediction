# app.py  – simple, clean UI version

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from geopy.geocoders import Nominatim
import streamlit as st
import folium
from streamlit_folium import st_folium
import joblib

# --------------------- PAGE CONFIG ---------------------
st.set_page_config(
    page_title="House Price Prediction Dashboard",
    page_icon="🏠",
    layout="wide"
)

# --------------------- LOAD BUNDLE ---------------------
@st.cache_resource
def load_bundle():
    bundle = joblib.load("house_price_bundle.joblib")
    feature_means = bundle["feature_means"]
    if not isinstance(feature_means, pd.Series):
        feature_means = pd.Series(feature_means, index=bundle["columns"])
    bundle["feature_means"] = feature_means
    return bundle

bundle = load_bundle()
best_model = bundle["model"]
columns = bundle["columns"]
feature_means = bundle["feature_means"]
center_lat = bundle["center_lat"]
center_lng = bundle["center_lng"]
r2 = bundle["r2"]

# --------------------- REVERSE GEOCODING ---------------------
@st.cache_data
def reverse_geocode(lat: float, lng: float) -> str:
    try:
        geolocator = Nominatim(user_agent="house_price_app_simple_ui")
        location = geolocator.reverse((lat, lng), language="en", timeout=10)
        if location and location.address:
            return location.address
        return ""
    except Exception:
        return ""

# --------------------- SIDEBAR: DATA INPUT ---------------------
st.sidebar.title("Data Input")
st.sidebar.caption("Fill in the house and amenity details, then click Predict Price.")

def def_val(k, default):
    try:
        return int(feature_means.get(k, default))
    except Exception:
        return default

def fmean(col, default):
    try:
        return float(feature_means.get(col, default))
    except Exception:
        return default

st.sidebar.subheader("🏠 House Details")
year = st.sidebar.number_input("Construction Year", value=def_val("Year", 2010), step=1)
bedrooms = st.sidebar.number_input("Bedrooms", value=def_val("RmNum", 3), step=1, min_value=0)
living = st.sidebar.number_input("Living Rooms", value=def_val("HllNum", 1), step=1, min_value=0)
kitchens = st.sidebar.number_input("Kitchens", value=def_val("KchNum", 1), step=1, min_value=0)
baths = st.sidebar.number_input("Bathrooms", value=def_val("BthNum", 2), step=1, min_value=0)

st.sidebar.subheader("📍 Amenities (counts & distances in meters)")
st.sidebar.markdown("**School**")
school_count = st.sidebar.number_input("School Count", value=int(fmean("EdcNum", 3)), step=1, min_value=0)
school_dist = st.sidebar.number_input("School Distance (m)", value=int(fmean("EdcDst", 1000)), step=10, min_value=0)

st.sidebar.markdown("**Hospital**")
hosp_count = st.sidebar.number_input("Hospital Count", value=int(fmean("HthNum", 2)), step=1, min_value=0)
hosp_dist = st.sidebar.number_input("Hospital Distance (m)", value=int(fmean("HthDst", 2000)), step=10, min_value=0)

st.sidebar.markdown("**Retail**")
retail_count = st.sidebar.number_input("Retail Count", value=int(fmean("RtlNum", 10)), step=1, min_value=0)
retail_dist = st.sidebar.number_input("Retail Distance (m)", value=int(fmean("RtlDst", 800)), step=10, min_value=0)

st.sidebar.markdown("**Restaurants**")
rest_count = st.sidebar.number_input("Restaurant Count", value=int(fmean("RstNum", 5)), step=1, min_value=0)
rest_dist = st.sidebar.number_input("Restaurant Distance (m)", value=int(fmean("RstDst", 1000)), step=10, min_value=0)

predict_clicked = st.sidebar.button("🔮 Predict Price")

# --------------------- MAIN: HEADER ---------------------
st.title("🏠 House Price Prediction Dashboard")
st.write(
    "Estimate house prices using a stacked ensemble model and an interactive map-based interface."
)

st.subheader("Model Performance")
st.write(f"**R² on test data:** `{r2:.3f}`")
st.write("Models used: Random Forest, XGBoost, LightGBM, Ridge, CatBoost (stacked/blended).")

st.markdown("---")

# --------------------- MAIN: MAP + LOCATION ---------------------
col_map, col_info = st.columns([2, 1])

with col_map:
    st.subheader("1️⃣ Select Location on Map")

    search_query = st.text_input(
        "Search for a city, area, or landmark (optional)",
        placeholder="e.g., Banjara Hills Hyderabad",
        key="search_location",
    )

    if st.button("Search & Center Map"):
        if search_query.strip():
            try:
                geolocator = Nominatim(user_agent="house_price_search_simple_ui")
                loc = geolocator.geocode(search_query, language="en", timeout=10)
                if loc:
                    st.session_state["click_location"] = (loc.latitude, loc.longitude)
                    st.success("Location found and map centered.")
                else:
                    st.error("Location not found. Try a different spelling.")
            except Exception:
                st.error("Error while searching. Please try again.")

    if "click_location" not in st.session_state:
        st.session_state["click_location"] = (center_lat, center_lng)

    m = folium.Map(
        location=st.session_state["click_location"],
        zoom_start=13,
        tiles=None
    )
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
        attr="CartoDB Voyager",
        name="Colorful Map",
        overlay=False,
        control=False
    ).add_to(m)

    folium.Marker(
        location=st.session_state["click_location"],
        tooltip="Selected Location"
    ).add_to(m)

    map_data = st_folium(m, height=420, width=800, key="map_simple_ui")

    if map_data and map_data.get("last_clicked") is not None:
        st.session_state["click_location"] = (
            map_data["last_clicked"]["lat"],
            map_data["last_clicked"]["lng"]
        )

    selected_lat, selected_lng = st.session_state["click_location"]
    st.caption("Tip: Click on the map to adjust the exact location.")

with col_info:
    st.subheader("2️⃣ Selected Location")
    st.write(f"**Latitude:** `{selected_lat:.5f}`")
    st.write(f"**Longitude:** `{selected_lng:.5f}`")

    address_text = reverse_geocode(selected_lat, selected_lng)
    st.write("**Approximate Address:**")
    if address_text:
        st.write(address_text)
    else:
        st.write("_Address unavailable for this point._")

    st.markdown("---")
    pred_container = st.container()

# --------------------- BUILD FEATURE VECTOR + PREDICT ---------------------
user_row = feature_means.copy()

# basic features
if "Year" in columns:
    user_row["Year"] = year
if "RmNum" in columns:
    user_row["RmNum"] = bedrooms
if "HllNum" in columns:
    user_row["HllNum"] = living
if "KchNum" in columns:
    user_row["KchNum"] = kitchens
if "BthNum" in columns:
    user_row["BthNum"] = baths

if "EdcNum" in columns:
    user_row["EdcNum"] = school_count
if "EdcDst" in columns:
    user_row["EdcDst"] = school_dist
if "HthNum" in columns:
    user_row["HthNum"] = hosp_count
if "HthDst" in columns:
    user_row["HthDst"] = hosp_dist
if "RtlNum" in columns:
    user_row["RtlNum"] = retail_count
if "RtlDst" in columns:
    user_row["RtlDst"] = retail_dist
if "RstNum" in columns:
    user_row["RstNum"] = rest_count
if "RstDst" in columns:
    user_row["RstDst"] = rest_dist

# derived features (same logic as training)
if "Year" in columns and "Age" in columns:
    user_row["Age"] = 2025 - user_row["Year"]
if all(c in columns for c in ["RmNum", "HllNum", "KchNum", "BthNum"]) and "RoomsTotal" in columns:
    user_row["RoomsTotal"] = (
        user_row["RmNum"] + user_row["HllNum"] + user_row["KchNum"] + user_row["BthNum"]
    )
if "EdcNum" in columns and "EdcDst" in columns and "SchoolAccess" in columns:
    user_row["SchoolAccess"] = user_row["EdcNum"] / (user_row["EdcDst"] + 1)
if "HthNum" in columns and "HthDst" in columns and "HealthAccess" in columns:
    user_row["HealthAccess"] = user_row["HthNum"] / (user_row["HthDst"] + 1)
if "RtlNum" in columns and "RtlDst" in columns and "RetailAccess" in columns:
    user_row["RetailAccess"] = user_row["RtlNum"] / (user_row["RtlDst"] + 1)
if "RstNum" in columns and "RstDst" in columns and "RestaurantAccess" in columns:
    user_row["RestaurantAccess"] = user_row["RstNum"] / (user_row["RstDst"] + 1)

# location
if "Lat" in columns:
    user_row["Lat"] = selected_lat
if "Lng" in columns:
    user_row["Lng"] = selected_lng

# assemble DataFrame in correct column order
user_df = pd.DataFrame([user_row[col] for col in columns], index=columns).T

# predict
predicted_price = None
if predict_clicked:
    predicted_price = float(best_model.predict(user_df)[0])

# show prediction
if predicted_price is not None:
    with pred_container:
        st.subheader("3️⃣ Predicted Price")
        st.success(f"Predicted house unit price (UntPrc): **{predicted_price:.2f}**")
        st.caption(
            "Based on the selected location and the input features from the sidebar."
        )
