#pragma once

#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include <Python.h>
#include <vector>

namespace mpds::python {

// These are binding implementation details, never exported by mpds-core.
void put_python_value(Row &row, const std::string &name, PyObject *value);
bool is_python_value(const Row &row, const std::string &name);
// New reference. The caller must DECREF it.
PyObject *get_python_value(const Row &row, const std::string &name);
void set_python_data_sample_value(codecs::DataSample &sample, PyObject *value);
PyObject *get_python_data_sample_value(const codecs::DataSample &sample);

void register_encoder(std::shared_ptr<DatasetCodecRegistry> registry,
                      const std::string &selector, const std::vector<std::string> &codecs,
                      PyObject *codec_class);
void register_decoder(std::shared_ptr<DatasetCodecRegistry> registry,
                      const std::string &selector, const std::vector<std::string> &codecs,
                      PyObject *codec_class);

} // namespace mpds::python
