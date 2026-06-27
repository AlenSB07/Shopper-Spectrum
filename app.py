import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# -------------------------
# LOAD MODELS
# -------------------------

kmeans = pickle.load(
    open(
        "kmeans_model.pkl",
        "rb"
    )
)

scaler = pickle.load(
    open(
        "scaler.pkl",
        "rb"
    )
)

# -------------------------
# BUILD RECOMMENDATION
# -------------------------

@st.cache_data
def build_similarity():

    df = pd.read_csv(
        "recommendation_data.csv"
    )

    customer_product = (
        df.pivot_table(
            index="CustomerID",
            columns="Description",
            values="Quantity",
            aggfunc="sum",
            fill_value=0
        )
    )

    similarity = cosine_similarity(
        customer_product.T
    )

    similarity_df = pd.DataFrame(
        similarity,
        index=customer_product.columns,
        columns=customer_product.columns
    )

    return similarity_df


similarity_df = build_similarity()

# -------------------------
# PRODUCT FUNCTION
# -------------------------

def recommend_product(
    product_name,
    top_n=5
):

    if product_name not in similarity_df.index:

        return None

    recommendations = (
        similarity_df[
            product_name
        ]
        .sort_values(
            ascending=False
        )[1:top_n+1]
        .index
        .tolist()
    )

    return recommendations


# -------------------------
# SEGMENT FUNCTION
# -------------------------

def predict_segment(
    recency,
    frequency,
    monetary
):

    values = scaler.transform(
        [
            [
                recency,
                frequency,
                monetary
            ]
        ]
    )

    cluster = (
        kmeans.predict(
            values
        )[0]
    )

    labels = {
        0: "Regular",
        1: "At-Risk",
        2: "High-Value",
        3: "Loyal"
    }

    return labels[cluster]


# -------------------------
# TITLE
# -------------------------

st.title(
    "🛒 Shopper Spectrum"
)

st.markdown(
    """
Customer Segmentation &
Product Recommendation System
"""
)

# -------------------------
# SIDEBAR
# -------------------------

page = st.sidebar.radio(
    "Select Module",
    [
        "Product Recommendation",
        "Customer Segmentation"
    ]
)

# ==========================
# PRODUCT RECOMMENDATION
# ==========================

if page == "Product Recommendation":

    st.header(
        "Product Recommendation"
    )

    product = st.text_input(
        "Enter Product Name"
    )

    if st.button(
        "Recommend"
    ):

        result = recommend_product(
            product
        )

        if result:

            st.success(
                "Recommended Products"
            )

            for i in result:

                st.write(
                    "✔",
                    i
                )

        else:

            st.error(
                "Product not found"
            )

# ==========================
# CUSTOMER SEGMENT
# ==========================

else:

    st.header(
        "Customer Segmentation"
    )

    recency = st.number_input(
        "Recency",
        min_value=0
    )

    frequency = st.number_input(
        "Frequency",
        min_value=0
    )

    monetary = st.number_input(
        "Monetary",
        min_value=0.0
    )

    if st.button(
        "Predict Segment"
    ):

        output = predict_segment(
            recency,
            frequency,
            monetary
        )

        st.success(
            f"Customer Segment: {output}"
        )
