// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "_bindings/python.hpp"
#include "mpds/utils/io.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>

namespace mpds::python {

class PythonFileIO final : public utils::FileIO {
  public:
    explicit PythonFileIO(PyObject* stream) : stream_(retain(stream)) {}

    std::uint64_t size() const override {
        std::lock_guard lock(mutex_);
        GIL gil;
        seek(0, SEEK_END);
        return unsigned_value(call(stream_.get(), "tell").get(), "tell");
    }

    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> out) override {
        std::lock_guard lock(mutex_);
        GIL gil;
        seek(offset, SEEK_SET);
        std::size_t total = 0;
        while (total < out.size()) {
            const auto requested = transfer_size(out.size() - total);
            PyRef result(PyObject_CallMethod(stream_.get(), "read", "n", requested));
            if (!result.get())
                python_error("read");
            if (result.get() == Py_None)
                throw std::runtime_error("read: binary stream would block");
            char* bytes;
            Py_ssize_t count;
            if (PyBytes_AsStringAndSize(result.get(), &bytes, &count) < 0)
                python_error("read");
            if (count > requested)
                throw std::runtime_error("read: binary stream returned more bytes than requested");
            if (count == 0)
                break;
            std::memcpy(out.data() + total, bytes, static_cast<std::size_t>(count));
            total += static_cast<std::size_t>(count);
        }
        return total;
    }

    void write_at(std::uint64_t offset, std::span<const std::uint8_t> in) override {
        std::lock_guard lock(mutex_);
        GIL gil;
        seek(offset, SEEK_SET);
        while (!in.empty()) {
            const auto requested = transfer_size(in.size());
            PyRef bytes(PyBytes_FromStringAndSize(
                reinterpret_cast<const char*>(in.data()), requested));
            if (!bytes.get())
                python_error("write");
            PyRef result = call(stream_.get(), "write", bytes.get());
            const auto count = unsigned_value(result.get(), "write");
            if (count == 0 || count > static_cast<std::uint64_t>(requested))
                throw std::runtime_error("write: binary stream returned an invalid byte count");
            in = in.subspan(static_cast<std::size_t>(count));
        }
    }

    void truncate(std::uint64_t size) override {
        std::lock_guard lock(mutex_);
        GIL gil;
        PyRef value(PyLong_FromUnsignedLongLong(size));
        if (!value.get())
            python_error("truncate");
        call(stream_.get(), "truncate", value.get());
    }

    void flush() override {
        std::lock_guard lock(mutex_);
        GIL gil;
        call(stream_.get(), "flush");
    }

  private:
    void seek(std::uint64_t offset, int whence) const {
        if (offset > std::numeric_limits<std::int64_t>::max())
            throw std::out_of_range("seek: MPDS file offset exceeds signed 64-bit limits");
        PyRef result(PyObject_CallMethod(stream_.get(), "seek", "Ki",
                                        static_cast<unsigned long long>(offset), whence));
        if (!result.get())
            python_error("seek");
    }

    static std::uint64_t unsigned_value(PyObject* value, const char* operation) {
        const auto number = PyLong_AsUnsignedLongLong(value);
        if (PyErr_Occurred())
            python_error(operation);
        return number;
    }

    static Py_ssize_t transfer_size(std::size_t size) {
        return static_cast<Py_ssize_t>(std::min<std::size_t>(size, 64 * 1024));
    }

    PythonHandle stream_;
    mutable std::mutex mutex_;
};

inline std::shared_ptr<utils::FileIO> python_file_io(PyObject* stream) {
    return std::make_shared<PythonFileIO>(stream);
}

} // namespace mpds::python
