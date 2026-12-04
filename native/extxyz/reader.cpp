// Numeric atom-column parser adapted from NepTrainKit src/native/io/module.cpp
// (1730b8c). Frame headers retain ASE's EXTXYZ semantics in the Python reader.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "fast_float.h"
#include <algorithm>
#include <cctype>
#include <string>

namespace py = pybind11;

static bool space(char value) {
    return std::isspace(static_cast<unsigned char>(value)) != 0;
}

// Return None for noncanonical input so ASE can handle its extended syntax.
static py::object parse_rows(py::bytes block, py::ssize_t rows, py::ssize_t columns) {
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(block.ptr(), &data, &size) < 0)
        throw py::error_already_set();
    if (rows <= 0 || columns <= 0 || rows > size || columns > size / rows)
        return py::none();

    py::array_t<double> values({rows, columns});
    auto out = values.mutable_unchecked<2>();
    py::list symbols(rows);
    const char* p = data;
    const char* end = data + size;
    for (py::ssize_t i = 0; i < rows; ++i) {
        const char* line_end = std::find(p, end, '\n');
        while (p < line_end && space(*p)) ++p;
        const char* start = p;
        while (p < line_end && !space(*p)) ++p;
        if (p == start || p - start > 2) return py::none();
        symbols[i] = py::str(start, p - start);
        for (py::ssize_t j = 0; j < columns; ++j) {
            while (p < line_end && space(*p)) ++p;
            const char* token = p;
            while (p < line_end && !space(*p)) ++p;
            double value;
            auto parsed = fast_float::from_chars(token, p, value);
            if (parsed.ec != std::errc() || parsed.ptr != p)
                return py::none();
            out(i, j) = value;
        }
        while (p < line_end && space(*p)) ++p;
        if (p != line_end) return py::none();
        p += p < end;
    }
    if (p != end) return py::none();
    return py::make_tuple(symbols, values);
}

PYBIND11_MODULE(_xyz, module) {
    module.def("parse_rows", &parse_rows);
}
