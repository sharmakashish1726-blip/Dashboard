uploaded_file = st.file_uploader( "Upload Mall_Customers.xlsx", type=["xlsx"] )
if uploaded_file is not None: df = pd.read_excel(uploaded_file)
else: 
    try: df = pd.read_excel("Mall_Customers.xlsx")
    except FileNotFoundError: st.info("Please upload the Mall_Customers.xlsx file.") 
    st.stop()
    import streamlit as st
    import pandas as pd
    import numpy as np 
    import matplotlib.pyplot as plt 
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
    st.title("Customer Segmentation Personality Dashboard") 
    st.write("Customer Segmentation using K-Means Clustering") # Kashish - Dataset Collection and Preparation
    uploaded_file = st.file_uploader( "Upload Mall_Customers.xlsx", type=["xlsx"] )
    if uploaded_file is not None: df = pd.read_excel(uploaded_file) 
    else: 
        try: df = pd.read_excel("Mall_Customers.xlsx")
        except FileNotFoundError: st.info("Please upload the Mall_Customers.xlsx file.") 
        st.stop()
         # Anjali - Data Cleaning 
        df.columns = df.columns.str.strip()
        df = df.drop_duplicates() 
        numeric_columns = df.select_dtypes(include=np.number).columns
        categorical_columns = df.select_dtypes(include="object").columns
        for col in numeric_columns: df[col] = df[col].fillna(df[col].median())
        for col in categorical_columns: 
            if df[col].isnull().any(): df[col] = df[col].fillna(df[col].mode()[0])
        required_columns = [ "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)" ]
        if not all(col in df.columns for col in required_columns):
             st.error("Dataset columns are not in the required format.")
             st.write("Required columns:", required_columns) 
             st.write("Available columns:", list(df.columns))
             st.stop() 
        # Anjali - Exploratory Data Analysis
        st.header("Exploratory Data Analysis")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Customers", len(df))
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Duplicate Records", df.duplicated().sum())
        st.subheader("Dataset Preview")
        st.dataframe(df.head())
        st.subheader("Dataset Information")
        st.write(df.describe()) 
        st.subheader("Missing Values") 
        st.write(df.isnull().sum()) 
        st.subheader("Gender Distribution")
        gender_counts = df["Gender"].value_counts()
        fig, ax = plt.subplots() 
        gender_counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("Gender") 
        ax.set_ylabel("Number of Customers") 
        st.pyplot(fig) 
        plt.close(fig) 
        # Anjali - Statistical Analysis 
        st.subheader("Statistical Analysis")
        st.write("Mean") 
        st.write(df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean()) 
        st.write("Median") 
        st.write(df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].median()) 
        st.write("Standard Deviation")
        st.write(df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].std())
         # Anjali - Elbow Method
        st.header("Elbow Method")
        X = df[["Annual Income (k$)", "Spending Score (1-100)"]] 
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        max_k = min(10, len(df) - 1) 
        if max_k < 2:
             st.error("At least 3 customer records are required.") 
             st.stop() 
             inertia = []
             for k in range(1, max_k + 1): model = KMeans(n_clusters=k, random_state=42, n_init=10)
             model.fit(X_scaled)
             inertia.append(model.inertia_) 
             fig, ax = plt.subplots() 
             ax.plot(range(1, max_k + 1), inertia, marker="o") 
             ax.set_xlabel("Number of Clusters (K)")
             ax.set_ylabel("Inertia") 
             ax.set_title("Elbow Method")
             st.pyplot(fig)
             plt.close(fig)
              # Kashish - K-Means Clustering
             st.header("K-Means Clustering") 
             selected_k = st.slider( "Select Number of Clusters", min_value=2, max_value=max_k, value=min(5, max_k) )
             kmeans = KMeans(n_clusters=selected_k, random_state=42, n_init=10) 
             df["Cluster"] = kmeans.fit_predict(X_scaled)
              # Anjali - Cluster Analysis
             st.header("Cluster Analysis")
             cluster_analysis = df.groupby("Cluster")[ ["Age", "Annual Income (k$)", "Spending Score (1-100)"] ].mean().round(2) 
             st.write(cluster_analysis) 
             # Veronica - Streamlit Dashboard
             st.header("Customer Dashboard") 
             st.sidebar.header("Customer Filters")
             gender_options = st.sidebar.multiselect( "Select Gender", options=df["Gender"].unique(), default=list(df["Gender"].unique()) )
             age_range = st.sidebar.slider( "Select Age Range", int(df["Age"].min()), int(df["Age"].max()), (int(df["Age"].min()), int(df["Age"].max())) )
             income_range = st.sidebar.slider( "Select Annual Income", int(df["Annual Income (k$)"].min()), int(df["Annual Income (k$)"].max()), (int(df["Annual Income (k$)"].min()), int(df["Annual Income (k$)"].max())) ) 
             spending_range = st.sidebar.slider( "Select Spending Score", int(df["Spending Score (1-100)"].min()), int(df["Spending Score (1-100)"].max()), (int(df["Spending Score (1-100)"].min()), int(df["Spending Score (1-100)"].max())) ) 
             filtered_df = df[ (df["Gender"].isin(gender_options)) & (df["Age"].between(age_range[0], age_range[1])) & (df["Annual Income (k$)"].between(income_range[0], income_range[1])) & (df["Spending Score (1-100)"].between(spending_range[0], spending_range[1])) ]
             st.subheader("Filtered Customer Data")
             st.dataframe(filtered_df)
             st.subheader("Filtered Customer Summary") 
             col1, col2 = st.columns(2) 
             col1.metric("Filtered Customers", len(filtered_df)) 
             col2.metric("Selected Clusters", filtered_df["Cluster"].nunique()) 
             # Veronica - Cluster Visualization 
             st.subheader("Customer Clusters") 
             fig, ax = plt.subplots()
             scatter = ax.scatter( filtered_df["Annual Income (k$)"], filtered_df["Spending Score (1-100)"], c=filtered_df["Cluster"], cmap="viridis" ) 
             ax.set_xlabel("Annual Income (k$)") 
             ax.set_ylabel("Spending Score (1-100)") 
             ax.set_title("Customer Segments") 
             fig.colorbar(scatter, ax=ax, label="Cluster")
             st.pyplot(fig)
             plt.close(fig)
             # Veronica - Cluster Distribution
             st.subheader("Cluster Distribution") 
             if not filtered_df.empty: 
                fig, ax = plt.subplots() 
                filtered_df["Cluster"].value_counts().sort_index().plot( kind="bar", ax=ax ) 
                ax.set_xlabel("Cluster") 
                ax.set_ylabel("Number of Customers")
                st.pyplot(fig)
                plt.close(fig)
            else: 
                st.warning("No customers found for the selected filters.")
                 # Veronica - Download Results 
                csv_data = filtered_df.to_csv(index=False).encode("utf-8")
                st.download_button( label="Download Customer Data", data=csv_data, file_name="customer_segments.csv", mime="text/csv" )
                st.success("Customer Segmentation Dashboard is Ready!")
