
import numpy as np

class TemporalRiskPropagation:
    def __init__(self, alpha=0.6, steps=3):
        self.alpha = alpha
        self.steps = steps

    def fit(self, edges, n_nodes):
        self.n_nodes = n_nodes
        self.scores = np.zeros(n_nodes)

        # initial risk
        for _, row in edges.iterrows():
            self.scores[int(row["src"])] += row["label"]

        self.scores = self.scores / (self.scores.max() + 1e-6)

        for _ in range(self.steps):
            new_scores = self.scores.copy()
            for _, row in edges.iterrows():
                s = int(row["src"])
                d = int(row["dst"])
                new_scores[d] += self.alpha * self.scores[s] * 0.1
            self.scores = new_scores / (new_scores.max() + 1e-6)

        return self

    def predict(self, nodes):
        return self.scores[nodes]
