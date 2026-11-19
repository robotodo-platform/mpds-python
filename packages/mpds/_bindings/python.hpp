#pragma once

#include "mpds/dataset.hpp"

#include <Python.h>
#include <dlpack/dlpack.h>

#include <any>
#include <memory>
#include <stdexcept>
#include <string>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace mpds::python {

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
    const char* message = description.get() ? PyUnicode_AsUTF8(description.get()) : nullptr;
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

inline PyRef wrap_native(const void* value, const char* capsule_name,
                         const char* module, const char* wrapper) {
    PyRef capsule(PyCapsule_New(const_cast<void*>(value), capsule_name, nullptr));
    if (!capsule.get())
        python_error(capsule_name);
    PyRef cls = module_type(module, wrapper);
    return call(cls.get(), "_from_native_capsule", capsule.get());
}

struct DLPackOwner {
    DLManagedTensorVersioned handle{};
    std::shared_ptr<void> source;
};

inline std::shared_ptr<const Tensor> adopt_dlpack(DLManagedTensorVersioned* handle) {
    auto source = std::shared_ptr<DLManagedTensorVersioned>(handle, [](auto* value) {
        GIL gil;
        if (value && value->deleter)
            value->deleter(value);
    });
    auto owner = std::make_unique<DLPackOwner>();
    owner->source = std::move(source);
    owner->handle = *handle;
    owner->handle.manager_ctx = owner.get();
    owner->handle.deleter = [](DLManagedTensorVersioned* value) {
        delete static_cast<DLPackOwner*>(value->manager_ctx);
    };
    return Tensor::from_dlpack(&owner.release()->handle);
}

// Legacy producers (including NumPy 1.x) own the same DLTensor metadata,
// but use a different managed-handle layout and deleter.
inline std::shared_ptr<const Tensor> adopt_legacy_dlpack(DLManagedTensor* handle) {
    auto source = std::shared_ptr<DLManagedTensor>(handle, [](auto* value) {
        GIL gil;
        if (value && value->deleter)
            value->deleter(value);
    });
    auto owner = std::make_unique<DLPackOwner>();
    owner->source = std::move(source);
    owner->handle.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    owner->handle.dl_tensor = handle->dl_tensor;
    owner->handle.manager_ctx = owner.get();
    owner->handle.deleter = [](DLManagedTensorVersioned* value) {
        delete static_cast<DLPackOwner*>(value->manager_ctx);
    };
    return Tensor::from_dlpack(&owner.release()->handle);
}

inline DLManagedTensor* export_legacy_dlpack(const Tensor& tensor) {
    struct Export {
        DLManagedTensor handle{};
        std::unique_ptr<DLManagedTensorVersioned, void (*)(DLManagedTensorVersioned*)> source;
        explicit Export(DLManagedTensorVersioned* value)
            : source(value, [](auto* p) { p->deleter(p); }) {}
    };
    auto owner = std::make_unique<Export>(tensor.to_dlpack());
    owner->handle.dl_tensor = owner->source->dl_tensor;
    owner->handle.manager_ctx = owner.get();
    owner->handle.deleter = [](DLManagedTensor* value) {
        delete static_cast<Export*>(value->manager_ctx);
    };
    return &owner.release()->handle;
}

inline std::vector<std::string> row_keys(const Row& row) {
    std::vector<std::string> names;
    names.reserve(row.size());
    for (const auto& [name, value] : row)
        names.push_back(name);
    return names;
}

inline std::optional<DataType> column_type(const DatasetSpec& spec,
                                           const std::string& column) {
    const auto* v2 = std::get_if<DatasetSpecV2>(&spec.data);
    if (!v2)
        return std::nullopt;
    const auto found = v2->columns.find(column);
    if (found == v2->columns.end())
        return std::nullopt;
    return std::visit([](const auto& value) { return value.type; }, found->second);
}

inline Value python_value(PyObject* value) {
    return Value{std::in_place_type<std::any>, retain(value)};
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
