import networkx as nx

def recommend_friends(G, user_id, top_n=5):
    if user_id not in G:
        print("User not found!")
        return []

    # Get Jaccard similarity scores
    preds = nx.jaccard_coefficient(G, [(user_id, n) 
                                       for n in G.nodes() 
                                       if n != user_id and not G.has_edge(user_id, n)])

    # Sort by score
    sorted_preds = sorted(preds, key=lambda x: x[2], reverse=True)

    recommendations = sorted_preds[:top_n]

    return recommendations