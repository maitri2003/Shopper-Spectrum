import streamlit as st
import pandas as pd
import joblib

# Load saved models
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("rfm_scaler.pkl")
similarity_df = pd.read_pickle("product_similarity.pkl")

# ---------------------------
# UI Layout
# ---------------------------

st.title("🛒 Shopper Spectrum")

st.sidebar.title("Choose Module")
option = st.sidebar.radio("Select Module", ["Product Recommendation", "Customer Segmentation"])

# ---------------------------
# Module 1: Product Recommendation
# ---------------------------

if option == "Product Recommendation":
    st.header("🔎 Product Recommendation System")
    product_code = st.text_input("Enter Product Code (e.g., 85123A)")
    
    if st.button("Get Recommendations"):
        if product_code in similarity_df.columns:
            similar_items = similarity_df[product_code].sort_values(ascending=False)[1:6]
            st.success("Top 5 Similar Products:")
            for idx, (code, score) in enumerate(similar_items.items(), 1):
                st.markdown(f"{idx}. **Product Code:** {code} | Similarity Score: `{score:.2f}`")
        else:
            st.error("Product not found. Please try another code.")

# ---------------------------
# Module 2: Customer Segmentation
# ---------------------------

if option == "Customer Segmentation":
    st.header("👤 Customer Segmentation Predictor")

    r = st.number_input("Recency (days since last purchase)", min_value=0)
    f = st.number_input("Frequency (number of purchases)", min_value=0)
    m = st.number_input("Monetary (total spend)", min_value=0.0)

    if st.button("Predict Segment"):
        input_data = scaler.transform([[r, f, m]])
        cluster = kmeans.predict(input_data)[0]

        segment_map = {
            0: "High-Value",
            1: "Regular",
            2: "Occasional",
            3: "At-Risk",
            4: "Needs Nurturing",
            5: "Potential Loyalist",
            6: "Lost",
            7: "New Customer"
        }
        cluster_id = int(cluster)
        segment = segment_map.get(cluster_id, f"Unknown Segment (Cluster {cluster_id})")
        st.success(f"Predicted Segment: **{segment}**")


   

