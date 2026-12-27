#pragma once

#include "../common/common.h"

namespace easygraph {
// py::list may borrow an existing list. A label's __hash__ can resize
// the caller's list while native code is still resolving its entries.
inline py::list selected_labels(py::handle request) {
    auto labels = py::reinterpret_steal<py::list>(PySequence_List(request.ptr()));
    if (!labels) throw py::error_already_set();
    return labels;
}
}  // namespace easygraph
