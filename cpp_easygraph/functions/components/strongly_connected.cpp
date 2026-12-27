#include "strongly_connected.h"
#include "connected.h"

py::object strongly_connected_components(py::object G) {
    return connected_component_directed(G);
}

py::object strongly_connected_components_iteration_impl(py::object G) {
    return connected_component_directed(G);
}
