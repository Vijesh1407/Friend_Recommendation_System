import networkx as nx

def build_graph(nodes_df, edges_df):
    G = nx.Graph()

    # Add nodes
    for _, row in nodes_df.iterrows():
        G.add_node(row['id'], 
                   name=row['name'], 
                   developer_type=row['developer_type'])

    # Add edges
    for _, row in edges_df.iterrows():
        G.add_edge(row['id_1'], row['id_2'])

    print("Graph Created")
    print("Total Nodes:", G.number_of_nodes())
    print("Total Edges:", G.number_of_edges())

    return G