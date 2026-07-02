
import numpy as np
import pandas as pd

def generate_transaction_graph(n_nodes=200, n_edges=800, fraud_ratio=0.1, seed=42):
    np.random.seed(seed)

    nodes = np.arange(n_nodes)
    edges = []

    for _ in range(n_edges):
        src = np.random.randint(0, n_nodes)
        dst = np.random.randint(0, n_nodes)
        amt = np.random.exponential(50)
        time = np.random.randint(1, 100)
        edges.append([src, dst, amt, time])

    df = pd.DataFrame(edges, columns=["src","dst","amount","time"])

    # fraud nodes
    fraud_nodes = set(np.random.choice(nodes, int(n_nodes*fraud_ratio), replace=False))

    df["label"] = df["src"].apply(lambda x: 1 if x in fraud_nodes else 0)

    return df, n_nodes
