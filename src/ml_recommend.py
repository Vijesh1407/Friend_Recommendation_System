import joblib
import networkx as nx
import numpy as np


def generate_features(G, u, v):
    cn = len(list(nx.common_neighbors(G, u, v)))
    jaccard = list(nx.jaccard_coefficient(G, [(u, v)]))[0][2]
    aa = list(nx.adamic_adar_index(G, [(u, v)]))[0][2]
    pa = list(nx.preferential_attachment(G, [(u, v)]))[0][2]
    dev_match = int(G.nodes[u]['developer_type'] ==
                    G.nodes[v]['developer_type'])

    return [cn, jaccard, aa, pa, dev_match]


def ml_recommend(G, user_id,
                 model_path="../models/link_model.pkl",
                 top_n=10):

    model = joblib.load(model_path)

    candidates = [node for node in G.nodes()
                  if node != user_id and not G.has_edge(user_id, node)]

    scores = []

    for node in candidates:
        features = np.array(generate_features(G, user_id, node)).reshape(1, -1)
        prob = model.predict_proba(features)[0][1]
        scores.append((node, prob))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    return scores[:top_n]