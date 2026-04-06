import pandas as pd

def load_data(nodes_path, edges_path):
    nodes_df = pd.read_csv(nodes_path)
    edges_df = pd.read_csv(edges_path)

    print("Nodes Loaded:", nodes_df.shape)
    print("Edges Loaded:", edges_df.shape)

    return nodes_df, edges_df