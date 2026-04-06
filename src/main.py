from load_data import load_data
from build_graph import build_graph
from hybrid_recommend import hybrid_recommend
from train_model import train_link_prediction_model
from ml_recommend import ml_recommend
from hub_analysis import get_top_hubs, add_new_user, connect_to_hubs, count_hubs


def main():
    nodes_path = "../data/nodes.csv"
    edges_path = "../data/edges.csv"

    # Load Data
    nodes_df, edges_df = load_data(nodes_path, edges_path)

    # Build Graph
    G = build_graph(nodes_df, edges_df)

    print("\n====== FRIEND RECOMMENDATION SYSTEM ======")
    print("1 - Hybrid Recommendation (Option A)")
    print("2 - Train ML Model (Option B)")
    print("3 - ML Recommendation (Using Saved Model)")
    print("4 - Add New User & Connect to Hubs")
    print("5 - Count Total Hubs in Network")
    print("==========================================")

    choice = input("Enter your choice: ")

    # OPTION A — HYBRID
    if choice == "1":
        user_id = int(input("Enter User ID for recommendation: "))

        recommendations = hybrid_recommend(
            G,
            user_id,
            top_n=10,
            w1=0.25,
            w2=0.25,
            w3=0.25,
            w4=0.25
        )

        print("\nTop Hybrid Friend Recommendations:\n")

        for node_id, score in recommendations:
            name = G.nodes[node_id]['name']
            dev_type = G.nodes[node_id]['developer_type']
            print(f"ID: {node_id} | Name: {name} | DevType: {dev_type} | Score: {score:.4f}")

    # OPTION B — TRAIN MODEL
    elif choice == "2":
        print("\nTraining Machine Learning Model...\n")
        train_link_prediction_model(G)

    # OPTION C — USE TRAINED MODEL
    elif choice == "3":
        user_id = int(input("Enter User ID for ML recommendation: "))

        recommendations = ml_recommend(G, user_id)

        print("\nTop ML Friend Recommendations:\n")

        for node_id, prob in recommendations:
            name = G.nodes[node_id]['name']
            dev_type = G.nodes[node_id]['developer_type']
            print(f"ID: {node_id} | Name: {name} | DevType: {dev_type} | Probability: {prob:.4f}")

    # OPTION D — ADD NEW USER + HUB CONNECTION
    elif choice == "4":

        new_id = int(input("Enter New User ID: "))
        name = input("Enter User Name: ")
        developer_type = int(input("Enter Developer Type (0 or 1): "))

        success = add_new_user(G, new_id, name, developer_type)

        if success:
            hubs = get_top_hubs(G, top_n=5)

            print("\nTop 5 Hubs in Network:")
            for hub_id, degree in hubs:
                hub_name = G.nodes[hub_id]['name']
                print(f"Hub ID: {hub_id} | Name: {hub_name} | Degree: {degree}")

            connect_to_hubs(G, new_id, hubs)

            recommendations = hybrid_recommend(G, new_id, top_n=10)

            print("\nRecommendations for New User:\n")
            for node_id, score in recommendations:
                rec_name = G.nodes[node_id]['name']
                dev_type = G.nodes[node_id]['developer_type']
                print(f"ID: {node_id} | Name: {rec_name} | DevType: {dev_type} | Score: {score:.4f}")

    # OPTION E — COUNT HUBS
    elif choice == "5":

        threshold = int(input("Enter degree threshold to define hub: "))

        hubs = count_hubs(G, threshold=threshold)

        print(f"\nTotal Hubs with degree >= {threshold}: {len(hubs)}\n")

        for hub in hubs:
            name = G.nodes[hub]['name']
            degree = G.degree(hub)
            print(f"Hub ID: {hub} | Name: {name} | Degree: {degree}")

    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()