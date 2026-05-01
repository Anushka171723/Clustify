from statistics import mode
import re
import io
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import streamlit as st


@st.cache_data
def load_file(file) -> pd.DataFrame:
    file_name = file.name.lower()
    if file_name.endswith('.csv') :
        encodings = ["utf-8", "utf-8-sig", "latin-1"]
        for enc in encodings:
            try:
                df = pd.read_csv(file, encoding=enc, low_memory=False)
                return df
            except:
                continue
            raise ValueError("csv  encoding is not supported.")
    elif file_name.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file)
        return df
    else:
        raise ValueError("File type is not supported.")


def clean_column_names(df):

    original_cols = df.columns.tolist()

    cleaned_cols = [
        re.sub(r'[^a-z0-9]', "", col.lower())
        for col in df.columns
    ]
    df.columns = cleaned_cols

    clean_original = dict(zip(cleaned_cols, original_cols))
    original_clean = dict(zip(original_cols, cleaned_cols))
    
    return df, clean_original, original_clean


def check_rfm(df):
    customer_columns = []
    date_columns = []
    monetary_columns = []

    customer_key = ['customer', 'custid', 'customerid', 'clientid', 'client','id']
    for col in df.columns:
        if any(key in col for key in customer_key):
            customer_columns.append(col)
            
        date_key = ['invoicedate','orderdate','date', 'time', 'timestamp', 'invoice', 'order', 'purchase','recency', 'frequency']
    for col in df.columns:
        if any(key in col for key in date_key):
            date_columns.append(col)
            
    monetary_key = ['unitprice', 'quantity', 'price','unit','monetary','amount', 'cost', 'revenue', 'sales','total',]
    for col in df.columns:
        if any(key in col for key in monetary_key):
            monetary_columns.append(col)
            
    
    rfm_applicable= False
    if customer_columns and date_columns and monetary_columns:
        rfm_applicable = True
    return {
        'customer_col' : customer_columns,
        'date_col' : date_columns,
        'monetary_col' : monetary_columns,
        'rfm_applicable': rfm_applicable
    }


def handle_outliers(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    # only numeric columns from your selected features
    num = df.select_dtypes(include="number")
    if num.empty:
        return df

    q1 = num.quantile(0.25)
    q3 = num.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    # row is outlier if any selected numeric feature is outside bounds
    outlier_rows = ((num < lower) | (num > upper)).any(axis=1)

    return df.loc[~outlier_rows]


def numeric_columns(df: pd.DataFrame):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def detect_basic_columns(df):

    income_keywords = ["income", "annualincome"]
    spending_keywords = ["spending", "spendingscore", "score"]

    income_cols = []
    spending_cols = []

    for col in df.columns:

        if any(key in col for key in income_keywords):
            income_cols.append(col)

        if any(key in col for key in spending_keywords):
            spending_cols.append(col)

    basic_clustering = bool(income_cols and spending_cols)

    return {
        "income_cols": income_cols,
        "spending_cols": spending_cols,
        "basic_clustering": basic_clustering
    }
