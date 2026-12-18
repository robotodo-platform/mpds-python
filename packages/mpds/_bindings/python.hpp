// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mpds/dataset.hpp"

#include <Python.h>
#include <dlpack/dlpack.h>

#include <any>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace mpds::python {

inline Selection interval_selection(std::optional<Timestamp> begin,
                                    std::optional<Timestamp> end,
                                    bool include_begin, bool include_end,
                                    std::optional<std::vector<std::string>> keys) {
    return {.coords = Interval{begin, end, include_begin, include_end},
            .keys = std::move(keys)};
}

inline Selection discrete_selection(std::vector<Timestamp> coords,
                                    std::optional<std::vector<std::string>> keys) {
    return {.coords = std::move(coords), .keys = std::move(keys)};
}

class GIL {
  public:
    GIL() : state_(PyGILState_Ensure()) {}
    ~GIL() { PyGILState_Release(state_); }

    GIL(const GIL&) = delete;
    GIL& operator=(const GIL&) = delete;

  private:
    PyGILState_STATE state_;
};

struct PyRef {
    // PyRef is used only inside a GIL-owning scope; its destructor decrefs.
    explicit PyRef(PyObject* value = nullptr) : value(value) {}
    ~PyRef() { Py_XDECREF(value); }

    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    PyRef(PyRef&& other) noexcept : value(std::exchange(other.value, nullptr)) {}

    PyObject* get() const { return value; }
    PyObject* release() { return std::exchange(value, nullptr); }

    PyObject* value;
};

using PythonHandle = std::shared_ptr<PyObject>;

inline PythonHandle retain(PyObject* value) {
    // Called from Cython entry points or instantiate(), which already hold
    // the GIL. Only the shared_ptr deleter may run on an arbitrary C++ thread.
    if (!value)
        throw std::invalid_argument("null Python object");
    Py_INCREF(value);
    return PythonHandle(value, [](PyObject* object) {
        if (!Py_IsInitialized())
            return;
        GIL gil;
        Py_DECREF(object);
    });
}

[[noreturn]] inline void python_error(const char* action) {
    // All callers are Python C-API helpers entered with the GIL held.
    PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
    PyErr_Fetch(&type, &value, &traceback);
    PyRef type_ref(type), value_ref(value), traceback_ref(traceback);
    PyRef description(value ? PyObject_Str(value) : nullptr);
    PyRef encoded(description.get() ? PyUnicode_AsUTF8String(description.get()) : nullptr);
    const char* message = encoded.get() ? PyBytes_AsString(encoded.get()) : nullptr;
    std::string text = action;
    if (message)
        text += std::string(": ") + message;
    PyErr_Clear();
    throw std::runtime_error(text);
}

inline PyRef attr(PyObject* source, const char* name) {
    PyRef result(PyObject_GetAttrString(source, name));
    if (!result.get())
        python_error(name);
    return result;
}

inline PyRef module_type(const char* module, const char* name) {
    PyRef imported(PyImport_ImportModule(module));
    if (!imported.get())
        python_error(module);
    return attr(imported.get(), name);
}

inline PyRef call(PyObject* instance, const char* method, PyObject* argument = nullptr) {
    PyRef result(argument ? PyObject_CallMethod(instance, method, "O", argument)
                          : PyObject_CallMethod(instance, method, ""));
    if (!result.get())
        python_error(method);
    return result;
}

template <typename T>
PyObject* owned_capsule(const T& value, const char* name) {
    auto owner = std::make_unique<T>(value);
    auto capsule = PyCapsule_New(owner.get(), name, [](PyObject* capsule) {
        delete static_cast<T*>(PyCapsule_GetPointer(capsule, PyCapsule_GetName(capsule)));
    });
    if (capsule)
        owner.release();
    return capsule;
}

inline PyObject* tensor_capsule(const std::shared_ptr<const Tensor>& value) {
    return owned_capsule(value, "mpds.Tensor");
}

inline PyObject* image_capsule(const std::shared_ptr<const Image>& value) {
    return owned_capsule(value, "mpds.Image");
}

inline PyObject* registry_capsule(const std::shared_ptr<DatasetCodecRegistry>& value) {
    return owned_capsule(value, "mpds.DatasetCodecRegistry");
}

inline PyRef wrap_native(const void* value, const char* capsule_name,
                         const char* module, const char* wrapper) {
    PyRef capsule(PyCapsule_New(const_cast<void*>(value), capsule_name, nullptr));
    if (!capsule.get())
        python_error(capsule_name);
    PyRef cls = module_type(module, wrapper);
    return call(cls.get(), "_from_native_capsule", capsule.get());
}

inline Object spec_to_object(const DatasetSpec& spec) {
    Object document = Object::object();
    document["version"] = spec.version.serialize();
    document["coords"] =
        std::visit([](const auto& type) { return type.serialize(); }, spec.coords);
    document["columns"] = Object::object();
    for (const auto& [name, type] : spec.columns)
        document["columns"][name] =
            std::visit([](const auto& item) { return item.serialize(); }, type);
    return document;
}

inline Value python_value(PyObject* value) {
    return Value{std::in_place_type<std::any>, retain(value)};
}

inline Buffer wrap_python_buffer(PyObject* owner, const void* data, std::size_t size) {
    return Buffer::wrap(retain(owner), data, size, {});
}

// Requires the GIL. Returns a new reference; Cython's `object` declaration
// takes ownership of that reference.
inline PyObject* to_python_value(const Value& value) {
    if (const auto* tensor = std::get_if<std::shared_ptr<const Tensor>>(&value))
        return wrap_native(tensor, "mpds.Tensor", "mpds.datatypes.tensor", "Tensor").release();
    if (const auto* image = std::get_if<std::shared_ptr<const Image>>(&value))
        return wrap_native(image, "mpds.Image", "mpds.datatypes.image", "Image").release();
    const auto* opaque = std::get_if<std::any>(&value);
    const auto* handle = opaque ? std::any_cast<PythonHandle>(opaque) : nullptr;
    if (!handle || !*handle)
        throw std::invalid_argument("value has no Python representation");
    return Py_NewRef(handle->get());
}

} // namespace mpds::python
