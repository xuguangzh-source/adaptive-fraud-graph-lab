
import pandas as pd

def build_features(df):
    agg = df.groupby("src").agg({
        "amount": ["mean","max","count"],
        "dst": "count"
    })
    agg.columns = ["amt_mean","amt_max","tx_count","out_degree"]
    agg = agg.fillna(0)
    return agg, df
