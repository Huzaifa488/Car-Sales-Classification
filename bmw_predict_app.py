import streamlit as st
import pandas as pd

df = pd.read_csv("BMW.csv")

st.title(" BMW Car Sales Classification App")


main_feature = st.selectbox("Select main feature to filter by:", df.columns[:-1])  # Exclude Sales_Classification


if df[main_feature].dtype == 'object':
    main_value = st.selectbox(f"Select a value for '{main_feature}':", df[main_feature].unique())
else:
    main_value = st.number_input(f"Enter a value for '{main_feature}':", value=float(df[main_feature].mean()))


filtered_df = df[df[main_feature] == main_value]


st.markdown("### 🔍 Apply More Filters (optional)")


if st.checkbox("Filter by Year"):
    selected_year = st.selectbox("Select Year:", sorted(df["Year"].unique()))
    filtered_df = filtered_df[filtered_df["Year"] == selected_year]


if st.checkbox("Filter by Color"):
    selected_color = st.selectbox("Select Color:", df["Color"].unique())
    filtered_df = filtered_df[filtered_df["Color"] == selected_color]


if st.checkbox("Filter by Transmission"):
    selected_trans = st.selectbox("Select Transmission:", df["Transmission"].unique())
    filtered_df = filtered_df[filtered_df["Transmission"] == selected_trans]


if st.checkbox("Filter by Region"):
    selected_region = st.selectbox("Select Region:", df["Region"].unique())
    filtered_df = filtered_df[filtered_df["Region"] == selected_region]


st.markdown("###  Matching Car Results  ###")

if not filtered_df.empty:
    st.write(filtered_df)

    st.subheader("Sales Classification Summary")
    st.write(filtered_df[['Model', 'Year', 'Region', 'Sales_Classification']])
else:
    st.warning("No matching cars found.")
