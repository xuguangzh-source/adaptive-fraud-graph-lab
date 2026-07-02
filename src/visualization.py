
import matplotlib.pyplot as plt

def plot_scores(scores, path="risk.png"):
    plt.figure()
    plt.hist(scores, bins=30)
    plt.title("Risk Score Distribution")
    plt.savefig(path)
