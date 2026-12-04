
import streamlit as st
import pandas as pd
import pickle

# --------------------------
# Load Dataset
# --------------------------

df = pd.read_csv(r"C:\Users\rajak\OneDrive\Desktop\AIML COACHING\women_Clothing project .csv")

# --------------------------
# Load Trained Model
# --------------------------

model_load = pickle.load(
    open("raja_krishna ML_project.save", "rb")
)

# --------------------------
# Title
# --------------------------

st.title("👗 Womens Clothing Units Sold Prediction")

st.write(
    "Enter Product Details To Predict Units Sold"
)

# --------------------------
# Dropdown Options
# --------------------------

category = st.selectbox(
    "Select Category",
    sorted(df["category"].dropna().unique())
)

subcategory = st.selectbox(
    "Select SubCategory",
    sorted(df["subcategory"].dropna().unique())
)

material = st.selectbox(
    "Select Material",
    sorted(df["material"].dropna().unique())
)

color = st.selectbox(
    "Select Color",
    sorted(df["color"].dropna().unique())
)

size = st.selectbox(
    "Select Size",
    sorted(df["size"].dropna().unique())
)

season = st.selectbox(
    "Select Season",
    sorted(df["season"].dropna().unique())
)

style = st.selectbox(
    "Select Style",
    sorted(df["style"].dropna().unique())
)

# --------------------------
# Numerical Inputs
# --------------------------

price_usd = st.number_input(
    "Price USD",
    min_value=0.0
)

discount_percent = st.number_input(
    "Discount Percent",
    min_value=0.0
)

rating = st.number_input(
    "Rating",
    min_value=0.0,
    max_value=5.0
)

review_count = st.number_input(
    "Review Count",
    min_value=0,
    step=1
)

stock_quantity = st.number_input(
    "Stock Quantity",
    min_value=0,
    step=1
)

return_rate = st.number_input(
    "Return Rate",
    min_value=0.0
)

# --------------------------
# Prediction Button
# --------------------------

if st.button("Predict Units Sold"):

    X_val = pd.DataFrame({
        "category": [category],
        "subcategory": [subcategory],
        "material": [material],
        "color": [color],
        "size": [size],
        "season": [season],
        "style": [style],
        "price_usd": [price_usd],
        "discount_percent": [discount_percent],
        "rating": [rating],
        "review_count": [review_count],
        "stock_quantity": [stock_quantity],
        "return_rate": [return_rate]
    })

    # One Hot Encoding

    X_val = pd.get_dummies(
        X_val,
        columns=["category", "size"],
        drop_first=True
    )

    # Match Training Columns

    X_val = X_val.reindex(
        columns=model_load.feature_names_in_,
        fill_value=0
    )

    # Prediction

    prediction = model_load.predict(X_val)

    st.success(
        f"Predicted Units Sold: {round(prediction[0],2)}"
    )

