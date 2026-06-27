import streamlit as st
import pickle
import numpy as np

# Load files
kmeans = pickle.load(
    open(
        'kmeans_model.pkl',
        'rb'
    )
)

scaler = pickle.load(
    open(
        'scaler.pkl',
        'rb'
    )
)

similarity_df = pickle.load(
    open(
        'product_similarity.pkl',
        'rb'
    )
)

# Title
st.title(
    "🛒 Shopper Spectrum"
)

menu = st.sidebar.selectbox(
    "Choose Module",
    [
        "Product Recommendation",
        "Customer Segmentation"
    ]
)

# Recommendation
if menu == "Product Recommendation":

    st.header(
        "Product Recommendation"
    )

    product = st.text_input(
        "Enter Product Name"
    )

    if st.button(
        "Get Recommendations"
    ):

        if (
            product
            in
            similarity_df.index
        ):

            rec = (
                similarity_df[
                    product
                ]
                .sort_values(
                    ascending=False
                )[1:6]
            )

            for i in rec.index:

                st.success(i)

        else:

            st.error(
                "Product not found"
            )

# Segmentation
else:

    st.header(
        "Customer Segmentation"
    )

    recency = st.number_input(
        "Recency"
    )

    frequency = st.number_input(
        "Frequency"
    )

    monetary = st.number_input(
        "Monetary"
    )

    if st.button(
        "Predict Cluster"
    ):

        x = scaler.transform(
            [
                [
                    recency,
                    frequency,
                    monetary
                ]
            ]
        )

        pred = (
            kmeans.predict(
                x
            )[0]
        )

        labels = {
            0:"Regular",
            1:"At-Risk",
            2:"High-Value",
            3:"Loyal"
        }

        st.success(
            labels[pred]
        )