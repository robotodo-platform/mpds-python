#include "adapter.hpp"
#include "../../_bindings/python.hpp"

#include <stdexcept>
#include <utility>

namespace mpds::python {
namespace {

// The Python wrappers directly own the corresponding mpds-core C++ structures.
// Capsules are only short-lived borrowed pointers; the wrappers copy the native
// value before the originating C++ stack frame expires.
PyRef python_encoded_sample(const codecs::EncodedDataSample &sample) {
  return wrap_native(&sample, "mpds.EncodedDataSample", "mpds.codecs._native",
                     "EncodedDataSample");
}

PyRef python_data_sample(const codecs::DataSample &sample) {
  return wrap_native(&sample, "mpds.DataSample", "mpds.codecs._native",
                     "DataSample");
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

void flush_python_codec(PyObject *instance) {
  GIL gil;
  PyRef result = call(instance, "flush");
  if (result.get() == Py_None)
    return;
  if (PyCoro_CheckExact(result.get()))
    call(result.get(), "close"); // Avoid an unawaited-coroutine warning.
  throw std::invalid_argument("Python codec flush() must be synchronous and return None");
}

template <typename NativeCodec> class PythonCodecAdapter : public NativeCodec {
public:
  explicit PythonCodecAdapter(PythonHandle instance)
      : instance_(std::move(instance)) {}

  codecs::CodecState state() const noexcept override {
    try {
      GIL gil;
      PyRef result = call(instance_.get(), "state");
      const auto value = PyLong_AsLong(result.get());
      if (PyErr_Occurred())
        python_error("state");
      if (value < static_cast<long>(codecs::CodecState::Unconfigured) ||
          value > static_cast<long>(codecs::CodecState::Closed))
        throw std::runtime_error("Python codec returned an invalid state");
      return static_cast<codecs::CodecState>(value);
    } catch (...) {
      GIL gil;
      PyErr_Clear();
      return codecs::CodecState::Closed;
    }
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

protected:
  PyObject *instance() const noexcept { return instance_.get(); }

private:
  PythonHandle instance_;
};

class Encoder final : public PythonCodecAdapter<codecs::DataEncoder> {
public:
  using PythonCodecAdapter::PythonCodecAdapter;

  void configure() override {
    GIL gil;
    call(instance(), "configure");
  }

  void encode(codecs::DataSample frame) override {
    GIL gil;
    PyRef value = python_data_sample(frame);
    call(instance(), "encode", value.get());
  }

  utils::Task<void> flush() override {
    flush_python_codec(instance());
    co_return;
  }

  void reset() override {
    GIL gil;
    call(instance(), "reset");
  }

  std::optional<codecs::EncodedDataSample> try_receive() override {
    GIL gil;
    PyRef result = call(instance(), "try_receive");
    if (result.get() == Py_None)
      return std::nullopt;
    return native_encoded_sample(result.get());
  }
};

class Decoder final : public PythonCodecAdapter<codecs::DataDecoder> {
public:
  using PythonCodecAdapter::PythonCodecAdapter;

  void reset() override {
    GIL gil;
    call(instance(), "reset");
  }

  void decode(codecs::EncodedDataSample sample) override {
    GIL gil;
    PyRef value = python_encoded_sample(sample);
    call(instance(), "decode", value.get());
  }

  std::optional<codecs::DataSample> try_receive() override {
    GIL gil;
    PyRef result = call(instance(), "try_receive");
    if (result.get() == Py_None)
      return std::nullopt;
    return native_data_sample(result.get());
  }

  utils::Task<void> flush() override {
    flush_python_codec(instance());
    co_return;
  }
};

} // namespace

void register_encoder(std::shared_ptr<DatasetCodecRegistry> registry,
                      const std::string &selector,
                      const std::vector<std::string> &codecs, PyObject *cls) {
  auto held = retain(cls);
  registry->register_encoder(
      selector,
      EncoderRegistration{
          .codecs = codecs,
          .factory =
              [held](std::string_view implementation,
                     const ColumnCreateOptions &options) -> codecs::Encoder {
            if (!implementation.empty() ||
                (options.device && options.device->type != DeviceType::CPU &&
                 options.device->type != DeviceType::Auto))
              throw std::invalid_argument(
                  "Python encoder does not support implementation or device");
            return std::make_unique<Encoder>(
                instantiate(held.get(), options.encoder_options));
          }});
}

void register_decoder(std::shared_ptr<DatasetCodecRegistry> registry,
                      const std::string &selector,
                      const std::vector<std::string> &codecs, PyObject *cls) {
  auto held = retain(cls);
  registry->register_decoder(
      selector,
      DecoderRegistration{
          .codecs = codecs,
          .factory =
              [held](std::string_view implementation,
                     const ColumnOpenOptions &options) -> codecs::Decoder {
            if (!implementation.empty() ||
                (options.device && options.device->type != DeviceType::CPU &&
                 options.device->type != DeviceType::Auto))
              throw std::invalid_argument(
                  "Python decoder does not support implementation or device");
            return std::make_unique<Decoder>(
                instantiate(held.get(), options.decoder_options));
          }});
}

} // namespace mpds::python
