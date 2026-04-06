import networkx as nx

# Get top N hubs (highest degree nodes)
def get_top_hubs(G, top_n=5):
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.items(),
                          key=lambda x: x[1],
                          reverse=True)
    return sorted_nodes[:top_n]


# Add a new user node
def add_new_user(G, new_id, name, developer_type):

    if new_id in G:
        print("User already exists!")
        return False

    G.add_node(new_id,
               name=name,
               developer_type=developer_type)

    print(f"New user {name} added successfully!")
    return True


# Connect new user to hubs
def connect_to_hubs(G, new_id, hubs):

    for hub_id, _ in hubs:
        G.add_edge(new_id, hub_id)

    print(f"Connected new user to {len(hubs)} hubs.")


# Optional: count hubs above threshold
def count_hubs(G, threshold=50):
    return [node for node, degree in G.degree()
            if degree >= threshold]