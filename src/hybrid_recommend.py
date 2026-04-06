import networkx as nx

def normalize_dict(score_dict):
    values = list(score_dict.values())

    if not values:
        return {}

    min_val = min(values)
    max_val = max(values)

    if max_val == min_val:
        return {k: 0 for k in score_dict}

    return {k: (v - min_val) / (max_val - min_val)
            for k, v in score_dict.items()}


def hybrid_recommend(G, user_id, top_n=10,
                     w1=0.25, w2=0.25, w3=0.25, w4=0.25):

    if user_id not in G:
        print("User not found!")
        return []

    candidates = [node for node in G.nodes()
                  if node != user_id and not G.has_edge(user_id, node)]

    # 1️⃣ Common Neighbors
    cn_scores = {}
    for node in candidates:
        cn_scores[node] = len(list(nx.common_neighbors(G, user_id, node)))

    # 2️⃣ Jaccard
    jaccard_scores = {v: p for _, v, p in
                      nx.jaccard_coefficient(G,
                                             [(user_id, n) for n in candidates])}

    # 3️⃣ Adamic-Adar
    aa_scores = {v: p for _, v, p in
                 nx.adamic_adar_index(G,
                                      [(user_id, n) for n in candidates])}

    # 4️⃣ Preferential Attachment
    pa_scores = {v: p for _, v, p in
                 nx.preferential_attachment(G,
                                            [(user_id, n) for n in candidates])}

    # Normalize
    cn_norm = normalize_dict(cn_scores)
    jaccard_norm = normalize_dict(jaccard_scores)
    aa_norm = normalize_dict(aa_scores)
    pa_norm = normalize_dict(pa_scores)

    # Combine
    final_scores = {}

    for node in candidates:
        final_scores[node] = (
            w1 * cn_norm.get(node, 0) +
            w2 * jaccard_norm.get(node, 0) +
            w3 * aa_norm.get(node, 0) +
            w4 * pa_norm.get(node, 0)
        )

    # Sort
    sorted_recommendations = sorted(final_scores.items(),
                                    key=lambda x: x[1],
                                    reverse=True)

    return sorted_recommendations[:top_n]