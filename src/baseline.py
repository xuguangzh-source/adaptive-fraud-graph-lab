
from sklearn.linear_model import LogisticRegression

def train_baseline(X, y):
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)
    return model
