#include "directed_graph.h"

#include "../common/utils.h"
#include "mutation.h"
#include "native_views.h"

DiGraph::DiGraph() : Graph() {

}

py::object DiGraph__init__(py::args args, py::kwargs kwargs) {
    py::object self = args[0];
    self.attr("__init__")();
    DiGraph& self_ = self.cast<DiGraph&>();
    py::dict graph_attr = kwargs;
    self_.graph.attr("update")(graph_attr);
    if (graph_attr.size()) ++self_.mutation_generation;
    return py::none();
}

py::object DiGraph_out_degree(py::object self, py::object weight) {
    auto& graph = self.cast<DiGraph&>();
    return native_views::degree(graph, weight, &graph.adj, nullptr, true);
}

py::object DiGraph_in_degree(py::object self, py::object weight) {
    auto& graph = self.cast<DiGraph&>();
    return native_views::degree(graph, weight, nullptr, &graph.pred, true);
}

py::object DiGraph_degree(py::object self, py::object weight) {
    auto& graph = self.cast<DiGraph&>();
    return native_views::degree(graph, weight, &graph.adj, &graph.pred, true);
}

py::object DiGraph_size(py::object self, py::object weight) {
    return native_views::size(self.cast<DiGraph&>(), weight, true);
}

py::object DiGraph_number_of_edges(py::object self, py::object u, py::object v) {
    return Graph_number_of_edges(self, u, v);
}

py::object DiGraph_neighbors(py::object self, py::object node) {
    return native_views::neighbors(self.cast<DiGraph&>(), node, true);
}

py::object DiGraph_predecessors(py::object self, py::object node) {
    auto& graph = self.cast<DiGraph&>();
    return native_views::neighbors(graph, node, false, &graph.pred);
}

node_t DiGraph_add_one_node(DiGraph& self, py::object label, py::object attrs = py::dict()) {
    node_attr_dict_factory data;
    graph_mutation::merge(data, attrs.cast<py::dict>());
    return graph_mutation::node(self, label, &self.pred, data);
}

py::object DiGraph_add_node(py::args args, py::kwargs kwargs) {
    DiGraph& self = args[0].cast<DiGraph&>();
    self.require_mutable();
    py::object one_node_for_adding = args[1];
    py::dict node_attr = kwargs;
    DiGraph_add_one_node(self, one_node_for_adding, node_attr);
    return py::none();
}

py::object DiGraph_add_nodes(DiGraph& self, py::list nodes_for_adding, py::list nodes_attr) {
    self.require_mutable();
    if (py::len(nodes_attr) != 0) {
        if (py::len(nodes_for_adding) != py::len(nodes_attr)) {
            PyErr_Format(PyExc_AssertionError, "Nodes and Attributes lists must have same length.");
            throw py::error_already_set();
        }
    }
    for (int i = 0; i < py::len(nodes_for_adding); i++) {
        py::object one_node_for_adding = nodes_for_adding[i];
        py::dict node_attr;
        if (py::len(nodes_attr)) {
            node_attr = nodes_attr[i].cast<py::dict>();
        } else {
            node_attr = py::dict();
        }
        DiGraph_add_one_node(self, one_node_for_adding, node_attr);
    }
    return py::none();
}

py::object DiGraph_add_nodes_from(py::args args, py::kwargs kwargs) {
    auto& self = args[0].cast<DiGraph&>();
    return graph_mutation::add_nodes(self, args[1], kwargs, &self.pred);
}

py::object DiGraph_remove_node(DiGraph& self, py::object node_to_remove) {
    return graph_mutation::remove(self, node_to_remove, &self.pred);
}

void DiGraph_remove_nodes(DiGraph& self, py::iterable nodes_to_remove) {
    graph_mutation::remove_nodes(self, nodes_to_remove, true, &self.pred);
}

void DiGraph_remove_nodes_from(DiGraph& self, py::iterable nodes) {
    graph_mutation::remove_nodes(self, nodes, false, &self.pred);
}

void DiGraph_add_one_edge(DiGraph& self, py::object a, py::object b, py::object attrs) {
    edge_attr_dict_factory data;
    graph_mutation::merge(data, attrs.cast<py::dict>());
    graph_mutation::connect(self, &self.pred, a, b, data);
}

py::object DiGraph_add_edge(py::args args, py::kwargs kwargs) {
    DiGraph& self = args[0].cast<DiGraph&>();
    self.require_mutable();
    py::object u_of_edge = args[1], v_of_edge = args[2];
    py::dict edge_attr = kwargs;
    DiGraph_add_one_edge(self, u_of_edge, v_of_edge, edge_attr);
    return py::none();
}

py::object DiGraph_add_edges(DiGraph& self, py::list edges_for_adding, py::list edges_attr) {
    self.require_mutable();
    if (py::len(edges_attr) != 0) {
        if (py::len(edges_for_adding) != py::len(edges_attr)) {
            PyErr_Format(PyExc_AssertionError, "Edges and Attributes lists must have same length.");
            throw py::error_already_set();
        }
    }
    for (int i = 0; i < py::len(edges_for_adding); i++) {
        py::sequence one_edge_for_adding = edges_for_adding[i].cast<py::sequence>();
        if (one_edge_for_adding.size() < 2) throw py::value_error("Expected an edge pair");
        py::dict edge_attr;
        if (py::len(edges_attr)) {
            edge_attr = edges_attr[i].cast<py::dict>();
        } else {
            edge_attr = py::dict();
        }
        DiGraph_add_one_edge(self, one_edge_for_adding[0], one_edge_for_adding[1], edge_attr);
    }
    return py::none();
}

py::object DiGraph_add_edges_from(py::args args, py::kwargs attr) {
    auto& self = args[0].cast<DiGraph&>();
    return graph_mutation::add_edges(self, args[1], attr, &self.pred);
}

py::object DiGraph_add_edges_from_file(DiGraph& self, py::str file, py::object weighted,
                                      py::object is_transform) {
    graph_mutation::read_edges(self, file.cast<std::string>(), weighted.cast<bool>(), &self.pred);
    if (is_transform.cast<bool>()) {
        self.links(true);
    }
    return py::none();
}

py::object DiGraph_add_weighted_edge(DiGraph& self, py::object u_of_edge, py::object v_of_edge, weight_t weight) {
    self.require_mutable();
    py::dict edge_attr;
    edge_attr["weight"] = weight;
    DiGraph_add_one_edge(self, u_of_edge, v_of_edge, edge_attr);
    return py::none();
}

void DiGraph_remove_edge(DiGraph& self, py::object u, py::object v) {
    graph_mutation::remove_edge(self, u, v, true, &self.pred);
}

void DiGraph_remove_edges(DiGraph& self, py::iterable edges) {
    graph_mutation::remove_edges(self, edges, true, &self.pred);
}

void DiGraph_remove_edges_from(DiGraph& self, py::iterable edges) {
    graph_mutation::remove_edges(self, edges, false, &self.pred);
}

py::object DiGraph_generate_linkgraph(py::object self, py::object weight){
    DiGraph& G_ = self.cast<DiGraph&>();
    std::string w = weight_to_string(weight);
    G_.links(true, w, !weight.is_none());
    return py::none();
}

py::object DiGraph_is_directed(py::object self) {
    return py::cast(true);
}

py::object DiGraph_py(py::object self) {
    return native_views::to_python(self.cast<DiGraph&>(), true);
}

py::object DiGraph::get_pred() {
    return native_views::build_view(*this, [&](native_views::AttributeFactory& factory) {
        auto forward = get_adj();
        auto result = factory.mapping();
        for (const auto& item : pred) {
            auto label = id_to_node[py::int_(item.first)].cast<py::object>();
            auto row = factory.mapping();
            for (const auto& edge : item.second) {
                auto u = id_to_node[py::int_(edge.first)].cast<py::object>();
                factory.put(row, u, forward[u][label].cast<py::object>());
            }
            factory.put(result, label, row);
        }
        return result;
    });
}

py::object DiGraph::get_edges() {
    return native_views::edges(*this, true);
}

