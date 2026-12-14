### Simple python script that loads a graph in gml format and outputs a JSON file with the edges
import json
import networkx as nx
import argparse
import os

def gml_to_json(input_file, output_file):
    
    # Load the graph based on file format
    graph = nx.read_graphml(input_file)
    print(len(graph.nodes))
    print(len(graph.edges))
    # Convert the graph to a list of edges
    edges = list(graph.edges(data=True))
    edges_list = [[u,v] for u, v, _ in edges]
    edges_dict = {"edges": edges_list
    }
    # Write the edges to a JSON file
    with open(output_file, 'w') as f:
        json.dump(edges_dict, f, indent=4)

    return

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a GML or GraphML file to a JSON file containing edges.")
    parser.add_argument("--gml_file", help="Path to the input GML or GraphML file")
    args = parser.parse_args()

    input_gml_file = args.gml_file
    output_json_file = os.path.splitext(input_gml_file)[0] + ".json"
    
    gml_to_json(input_gml_file, output_json_file)