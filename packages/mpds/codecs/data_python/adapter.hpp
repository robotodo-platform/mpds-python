// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/dataset.hpp"
#include "mpds/dataset/codec_registry.hpp"
#include <Python.h>
#include <vector>

namespace mpds::python {

void register_encoder(std::shared_ptr<DatasetCodecRegistry> registry, const std::string& selector,
                      const std::vector<std::string>& codecs, PyObject* codec_class);
void register_decoder(std::shared_ptr<DatasetCodecRegistry> registry, const std::string& selector,
                      const std::vector<std::string>& codecs, PyObject* codec_class);

} // namespace mpds::python
