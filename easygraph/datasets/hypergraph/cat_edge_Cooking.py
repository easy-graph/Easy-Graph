import os

import requests

from easygraph.utils.exception import EasyGraphError


def request_text_from_url(url):
    try:
        r = requests.get(url)
    except requests.ConnectionError:
        raise EasyGraphError("Connection Error!")

    if r.ok:
        return r.text
    else:
        raise EasyGraphError(f"Error: HTTP response {r.status_code}")


class cat_edge_Cooking:
    """Load cooking hyperedges and their labels, optionally from a local directory.

    Node and label IDs are one-based line numbers in the respective name files.
    """

    def __init__(self, data_root=None):
        self.data_root = data_root
        self.hyperedges_path = "https://gitlab.com/easy-graph/easygraph-data-cat-edge-cooking/-/raw/main/hyperedges.txt?inline=false"
        self.edge_labels_path = "https://gitlab.com/easy-graph/easygraph-data-cat-edge-cooking/-/raw/main/hyperedge-labels.txt?ref_type=heads&inline=false"
        self.node_names_path = "https://gitlab.com/easy-graph/easygraph-data-cat-edge-cooking/-/raw/main/main/node-labels.txt?ref_type=heads&inline=false"
        self.label_names_path = "https://gitlab.com/easy-graph/easygraph-data-cat-edge-cooking/-/raw/main/hyperedge-label-identities.txt?ref_type=heads&inline=false"
        self.generate_hypergraph(
            hyperedges_path=self.hyperedges_path,
            edge_labels_path=self.edge_labels_path,
            node_names_path=self.node_names_path,
            label_names_path=self.label_names_path,
        )

    def __getitem__(self, key: str):
        return self._content[key]

    def process_label_txt(self, data_str, delimiter="\n", transform_fun=str):
        data_str = data_str.strip()
        data_lst = data_str.split(delimiter)
        final_lst = []
        for data in data_lst:
            data = data.strip()
            data = transform_fun(data)
            final_lst.append(data)
        return final_lst

    @property
    def edge_labels(self):
        return self._edge_labels

    @property
    def node_names(self):
        return self._node_names

    @property
    def label_names(self):
        return self._label_names

    @property
    def hyperedges(self):
        return self._hyperedges

    def generate_hypergraph(
        self,
        hyperedges_path=None,
        edge_labels_path=None,
        node_names_path=None,
        label_names_path=None,
    ):
        def read(path):
            if self.data_root is None:
                return request_text_from_url(path)
            filename = os.path.basename(path.split("?", 1)[0])
            with open(os.path.join(self.data_root, filename)) as f:
                return f.read()

        def name_index(value, names, kind):
            number = int(value)
            if not 1 <= number <= len(names):
                raise EasyGraphError(
                    f"Cooking {kind} ID {number} has no matching name (expected"
                    f" 1..{len(names)})."
                )
            return number - 1

        node_names = self.process_label_txt(read(node_names_path))
        label_names = self.process_label_txt(read(label_names_path))
        hyperedges = [
            tuple(name_index(node, node_names, "node") for node in line.split())
            for line in read(hyperedges_path).splitlines()
            if line.strip()
        ]
        labels = self.process_label_txt(
            read(edge_labels_path),
            transform_fun=lambda x: name_index(x, label_names, "label"),
        )
        if len(labels) != len(hyperedges):
            raise EasyGraphError("Expected one label per cooking hyperedge.")
        self._node_names = node_names
        self._label_names = label_names
        self._hyperedges = hyperedges
        self._edge_labels = labels
        self._content = {
            "num_classes": len(self._label_names),
            "num_vertices": len(self._node_names),
            "num_edges": len(self._hyperedges),
            "edge_list": self._hyperedges,
            "labels": self._edge_labels,
            "edge_labels": self._edge_labels,
        }
