import networkx as nx
import random
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


def generate_features(G, u, v):
    # Common Neighbors
    cn = len(list(nx.common_neighbors(G, u, v)))

    # Jaccard
    jaccard = list(nx.jaccard_coefficient(G, [(u, v)]))[0][2]

    # Adamic-Adar
    aa = list(nx.adamic_adar_index(G, [(u, v)]))[0][2]

    # Preferential Attachment
    pa = list(nx.preferential_attachment(G, [(u, v)]))[0][2]

    # Developer Type Match
    dev_match = int(G.nodes[u]['developer_type'] ==
                    G.nodes[v]['developer_type'])

    return [cn, jaccard, aa, pa, dev_match]


# 🔥 NEW: Negative Sampling Function (Memory Safe)
def sample_negative_edges(G, num_samples):
    negatives = set()
    nodes = list(G.nodes())

    while len(negatives) < num_samples:
        u = random.choice(nodes)
        v = random.choice(nodes)

        if u != v and not G.has_edge(u, v):
            negatives.add((u, v))

    return list(negatives)


def train_link_prediction_model(G,
                                model_path="../models/link_model.pkl",
                                sample_size=50000):  # 🔥 limit training size

    print("Generating training data...")

    edges = list(G.edges())

    # 🔥 Use only a subset of edges for faster training
    edges_sample = random.sample(edges, min(sample_size, len(edges)))

    # 🔥 Generate equal number of negative samples
    negative_sample = sample_negative_edges(G, len(edges_sample))

    X = []
    y = []

    # Positive samples
    for u, v in edges_sample:
        X.append(generate_features(G, u, v))
        y.append(1)

    # Negative samples
    for u, v in negative_sample:
        X.append(generate_features(G, u, v))
        y.append(0)

    X = np.array(X)
    y = np.array(y)

    print("Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    print("Training model...")

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_prob)

    print("Model AUC Score:", round(auc, 4))

    joblib.dump(model, model_path)
    print("Model saved at:", model_path)

    return model