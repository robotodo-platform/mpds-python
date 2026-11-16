#include "adapter.hpp"

#include <any>
#include <deque>
#include <stdexcept>
#include <utility>

namespace mpds::python {
namespace {

class GIL {
public:
  GIL() : state_(PyGILState_Ensure()) {}
  ~GIL() { PyGILState_Release(state_); }
  GIL(const GIL &) = delete;
  GIL &operator=(const GIL &) = delete;

private:
  PyGILState_STATE state_;
};

// The owning reference is created and destroyed while holding the GIL.
using PythonHandle = std::shared_ptr<PyObject>;

PythonHandle retain(PyObject *value) {
  GIL gil;
  if (!value)
    throw std::invalid_argument("null Python object");
  Py_INCREF(value);
  return PythonHandle(value, [](PyObject *object) {
    if (!Py_IsInitialized())
      return; // Interpreter teardown: do not call into a destroyed runtime.
    GIL gil;
    Py_DECREF(object);
  });
}

struct PyRef {
  explicit PyRef(PyObject *value = nullptr) : value(value) {}
  ~PyRef() { Py_XDECREF(value); }
  PyRef(const PyRef &) = delete;
  PyRef &operator=(const PyRef &) = delete;
  PyRef(PyRef &&other) noexcept : value(std::exchange(other.value, nullptr)) {}
  PyObject *get() const { return value; }
  PyObject *release() { return std::exchange(value, nullptr); }
  PyObject *value;
};

[[noreturn]] void python_error(const char *action) {
  PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
  PyErr_Fetch(&type, &value, &traceback);
  PyRef type_ref(type), value_ref(value), traceback_ref(traceback);
  PyRef description(value ? PyObject_Str(value) : nullptr);
  const char *message =
      description.get() ? PyUnicode_AsUTF8(description.get()) : nullptr;
  std::string text = action;
  if (message)
    text += std::string(": ") + message;
  PyErr_Clear();
  throw std::runtime_error(text);
}

PyRef attr(PyObject *source, const char *name) {
  PyRef result(PyObject_GetAttrString(source, name));
  if (!result.get())
    python_error(name);
  return result;
}

PyRef module_type(const char *module, const char *name) {
  PyRef imported(PyImport_ImportModule(module));
  if (!imported.get())
    python_error(module);
  return attr(imported.get(), name);
}

PyRef call(PyObject *instance, const char *method,
           PyObject *argument = nullptr) {
  PyRef result(argument ? PyObject_CallMethod(instance, method, "O", argument)
                        : PyObject_CallMethod(instance, method, ""));
  if (!result.get())
    python_error(method);
  return result;
}

// The Python wrappers directly own the corresponding mpds-core C++ structures.
// Capsules are only short-lived borrowed pointers; the wrappers copy the native
// value before the originating C++ stack frame expires.
PyRef python_encoded_sample(const codecs::EncodedDataSample &sample) {
  PyRef capsule(PyCapsule_New(const_cast<codecs::EncodedDataSample *>(&sample),
                              "mpds.EncodedDataSample", nullptr));
  if (!capsule.get())
    python_error("EncodedDataSample capsule");
  PyRef cls = module_type("mpds.dataset.dataset", "EncodedDataSample");
  return call(cls.get(), "_from_native_capsule", capsule.get());
}

PyRef python_data_sample(const codecs::DataSample &sample) {
  PyRef capsule(PyCapsule_New(const_cast<codecs::DataSample *>(&sample),
                              "mpds.DataSample", nullptr));
  if (!capsule.get())
    python_error("DataSample capsule");
  PyRef cls = module_type("mpds.dataset.dataset", "DataSample");
  return call(cls.get(), "_from_native_capsule", capsule.get());
}

codecs::EncodedDataSample native_encoded_sample(PyObject *sample) {
  PyRef capsule = call(sample, "_native_capsule");
  auto *value = static_cast<codecs::EncodedDataSample *>(
      PyCapsule_GetPointer(capsule.get(), "mpds.EncodedDataSample"));
  if (!value)
    python_error("EncodedDataSample capsule");
  return *value;
}

codecs::DataSample native_data_sample(PyObject *sample) {
  PyRef capsule = call(sample, "_native_capsule");
  auto *value = static_cast<codecs::DataSample *>(
      PyCapsule_GetPointer(capsule.get(), "mpds.DataSample"));
  if (!value)
    python_error("DataSample capsule");
  return *value;
}

PythonHandle instantiate(PyObject *cls,
                         const std::map<std::string, std::string> &options) {
  GIL gil;
  PyRef kwargs(PyDict_New());
  PyRef args(PyTuple_New(0));
  if (!kwargs.get() || !args.get())
    python_error("codec constructor arguments");
  for (const auto &[key, value] : options) {
    PyRef param(PyUnicode_FromStringAndSize(value.data(), value.size()));
    if (!param.get() ||
        PyDict_SetItemString(kwargs.get(), key.c_str(), param.get()) < 0)
      python_error("codec options");
  }
  PyRef instance(PyObject_Call(cls, args.get(), kwargs.get()));
  if (!instance.get())
    python_error("codec constructor");
  return retain(instance.get());
}

class Encoder final : public codecs::DataEncoder {
public:
  explicit Encoder(PythonHandle instance) : instance_(std::move(instance)) {}

  codecs::CodecState state() const noexcept override {
    try {
      GIL gil;
      PyRef result = call(instance_.get(), "state");
      const auto state = PyLong_AsLong(result.get());
      if (PyErr_Occurred())
        python_error("state");
      return static_cast<codecs::CodecState>(state);
    } catch (...) {
      GIL gil;
      PyErr_Clear();
      return codecs::CodecState::Closed;
    }
  }
  void configure() override {
    GIL gil;
    call(instance_.get(), "configure");
  }
  void encode(codecs::DataSample frame) override {
    GIL gil;
    PyRef value = python_data_sample(frame);
    call(instance_.get(), "encode", value.get());
  }
  std::optional<codecs::EncodedDataSample> try_receive() override {
    GIL gil;
    PyRef result = call(instance_.get(), "try_receive");
    if (result.get() == Py_None)
      return std::nullopt;
    return native_encoded_sample(result.get());
  }
  utils::Task<void> flush() override {
    {
      GIL gil;
      PyRef coroutine = call(instance_.get(), "flush");
      if (coroutine.get() != Py_None) {
        PyRef asyncio(PyImport_ImportModule("asyncio"));
        if (!asyncio.get())
          python_error("asyncio");
        call(asyncio.get(), "run", coroutine.get());
      }
    }
    co_return;
  }
  void reset() override {
    GIL gil;
    call(instance_.get(), "reset");
  }
  void close() noexcept override {
    try {
      GIL gil;
      call(instance_.get(), "close");
    } catch (...) {
      GIL gil;
      PyErr_Clear();
    }
  }

private:
  PythonHandle instance_;
};

class Decoder final : public codecs::DataDecoder {
public:
  explicit Decoder(PythonHandle instance) : instance_(std::move(instance)) {}
  codecs::CodecState state() const noexcept override {
    try {
      GIL gil;
      PyRef result = call(instance_.get(), "state");
      const auto state = PyLong_AsLong(result.get());
      if (PyErr_Occurred())
        python_error("state");
      return static_cast<codecs::CodecState>(state);
    } catch (...) {
      GIL gil;
      PyErr_Clear();
      return codecs::CodecState::Closed;
    }
  }
  void decode(codecs::EncodedDataSample sample) override {
    GIL gil;
    PyRef value = python_encoded_sample(sample);
    call(instance_.get(), "decode", value.get());
  }
  std::optional<codecs::DataSample> try_receive() override {
    GIL gil;
    PyRef result = call(instance_.get(), "try_receive");
    if (result.get() == Py_None)
      return std::nullopt;
    return native_data_sample(result.get());
  }
  utils::Task<void> flush() override {
    {
      GIL gil;
      PyRef coroutine = call(instance_.get(), "flush");
      if (coroutine.get() != Py_None) {
        PyRef asyncio(PyImport_ImportModule("asyncio"));
        if (!asyncio.get())
          python_error("asyncio");
        call(asyncio.get(), "run", coroutine.get());
      }
    }
    co_return;
  }
  void reset() override {
    GIL gil;
    call(instance_.get(), "reset");
  }
  void close() noexcept override {
    try {
      GIL gil;
      call(instance_.get(), "close");
    } catch (...) {
      GIL gil;
      PyErr_Clear();
    }
  }

private:
  PythonHandle instance_;
};

} // namespace

void put_python_value(Row &row, const std::string &name, PyObject *value) {
  row.emplace(name, Value{std::in_place_type<std::any>, retain(value)});
}

bool is_python_value(const Row &row, const std::string &name) {
  return std::holds_alternative<std::any>(row.at(name));
}

PyObject *get_python_value(const Row &row, const std::string &name) {
  const auto &opaque = std::get<std::any>(row.at(name));
  const auto &object = std::any_cast<const PythonHandle &>(opaque);
  GIL gil;
  return Py_NewRef(object.get());
}

void set_python_data_sample_value(codecs::DataSample &sample, PyObject *value) {
  sample.value = Value{std::in_place_type<std::any>, retain(value)};
}

PyObject *get_python_data_sample_value(const codecs::DataSample &sample) {
  if (const auto *tensor = std::get_if<Tensor>(&sample.value)) {
    GIL gil;
    PyRef capsule(PyCapsule_New(const_cast<Tensor *>(tensor), "mpds.Tensor", nullptr));
    if (!capsule.get())
      python_error("Tensor capsule");
    PyRef cls = module_type("mpds.dataset.dataset", "Tensor");
    return call(cls.get(), "_from_native_capsule", capsule.get()).release();
  }
  const auto *opaque = std::get_if<std::any>(&sample.value);
  const auto *handle = opaque ? std::any_cast<PythonHandle>(opaque) : nullptr;
  if (!handle || !*handle)
    throw std::invalid_argument("DataSample requires a Python-owned value or Tensor");
  GIL gil;
  return Py_NewRef(handle->get());
}

void register_encoder(std::shared_ptr<DatasetCodecRegistry> registry,
                      const std::string &selector, const std::vector<std::string> &codecs,
                      PyObject *cls) {
  auto held = retain(cls);
  registry->register_encoder(
      selector, DataEncoderRegistration{
      .codecs = codecs,
      .factory = [held](std::string_view implementation,
                        const ColumnCreateOptions &options) {
        if (!implementation.empty() || options.device)
          throw std::invalid_argument(
              "Python encoder does not support implementation or device");
        return std::make_unique<Encoder>(
            instantiate(held.get(), options.encoder_options));
      }});
}

void register_decoder(std::shared_ptr<DatasetCodecRegistry> registry,
                      const std::string &selector, const std::vector<std::string> &codecs,
                      PyObject *cls) {
  auto held = retain(cls);
  registry->register_decoder(
      selector, DataDecoderRegistration{
      .codecs = codecs,
      .factory = [held](std::string_view implementation,
                        const ColumnOpenOptions &options) {
        if (!implementation.empty() || options.device)
          throw std::invalid_argument(
              "Python decoder does not support implementation or device");
        return std::make_unique<Decoder>(
            instantiate(held.get(), options.decoder_options));
      }});
}

} // namespace mpds::python
