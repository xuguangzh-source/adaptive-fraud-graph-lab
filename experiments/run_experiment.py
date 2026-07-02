
from src.data_generator import generate_transaction_graph
from src.preprocessing import build_features
from src.baseline import train_baseline
from src.model import TemporalRiskPropagation
from src.evaluation import evaluate
from src.visualization import plot_scores
import numpy as np

def main():
    df, n_nodes = generate_transaction_graph()

    features, df = build_features(df)

    # baseline
    X = features.values
    y = np.random.randint(0,2,len(X))

    baseline = train_baseline(X, y)
    baseline_pred = baseline.predict_proba(X)[:,1]

    # TRP model
    trp = TemporalRiskPropagation()
    trp.fit(df, n_nodes)

    node_ids = np.arange(len(features))
    trp_pred = trp.predict(node_ids)

    y_true = y[:len(trp_pred)]

    results = evaluate(y_true, trp_pred[:len(y_true)])

    print("TRP Results:", results)

    plot_scores(trp_pred)

if __name__ == "__main__":
    main()
