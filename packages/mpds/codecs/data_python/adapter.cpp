// SPDX-License-Identifier: Apache-2.0
#include "adapter.hpp"
#include "../../_bindings/python.hpp"

#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace mpds::python {
namespace {

PyRef codec_record(const char *type, std::initializer_list<PyObject *> fields) {
  auto cls = module_type("mpds.codecs.common", type);
  PyRef args(PyTuple_New(fields.size()));
  if (!args.get())
    python_error(type);
  Py_ssize_t index = 0;
  for (auto *field : fields)
    if (PyTuple_SetItem(args.get(), index++, Py_NewRef(field)) < 0)
      python_error(type);
  PyRef result(PyObject_CallObject(cls.get(), args.get()));
  if (!result.get())
    python_error(type);
  return result;
}

PyRef python_fraction(const std::optional<utils::Fraction> &value) {
  if (!value)
    return PyRef(Py_NewRef(Py_None));
  auto cls = module_type("fractions", "Fraction");
  PyRef result(PyObject_CallFunction(cls.get(), "LL",
                                     static_cast<long long>(value->numerator()),
                                     static_cast<long long>(value->denominator())));
  if (!result.get())
    python_error("Fraction");
  return result;
}

std::optional<utils::Fraction> native_fraction(PyObject *record, const char *name) {
  auto value = attr(record, name);
  if (value.get() == Py_None)
    return std::nullopt;
  auto numerator = attr(value.get(), "numerator");
  auto denominator = attr(value.get(), "denominator");
  auto n = PyLong_AsLongLong(numerator.get());
  auto d = PyLong_AsLongLong(denominator.get());
  if (PyErr_Occurred())
    python_error(name);
  return utils::Fraction(n, d);
}

PyRef python_bytes(const Bytes &bytes) {
  PyRef result(PyBytes_FromStringAndSize(
      reinterpret_cast<const char *>(bytes.data()), bytes.size()));
  if (!result.get())
    python_error("bytes");
  return result;
}

Bytes native_bytes(PyObject *record, const char *name) {
  auto bytes = attr(record, name);
  char *data;
  Py_ssize_t size;
  if (PyBytes_AsStringAndSize(bytes.get(), &data, &size) < 0)
    python_error(name);
  auto *begin = reinterpret_cast<const uint8_t *>(data);
  return {begin, begin + size};
}

PyRef python_encoded_sample(const codecs::EncodedDataSample &sample) {
  PyRef config = [&] {
    if (!sample.config)
      return PyRef(Py_NewRef(Py_None));
    const auto &value = *sample.config;
    PyRef uri(PyUnicode_FromStringAndSize(value.codec_uri.data(), value.codec_uri.size()));
    if (!uri.get())
      python_error("codec_uri");
    auto data = python_bytes(value.codec_privdata);
    return codec_record("DataConfig", {uri.get(), data.get()});
  }();
  PyRef packet = [&] {
    if (!sample.packet)
      return PyRef(Py_NewRef(Py_None));
    const auto &value = *sample.packet;
    auto data = python_bytes(value.data);
    auto timestamp = python_fraction(value.timestamp);
    auto duration = python_fraction(value.duration);
    PyRef type_value(PyLong_FromLong(static_cast<long>(value.type)));
    if (!type_value.get())
      python_error("packet type");
    auto type = codec_record("PacketType", {type_value.get()});
    auto decode_timestamp = python_fraction(value.decode_timestamp);
    auto decode_duration = python_fraction(value.decode_duration);
    return codec_record("Packet", {data.get(), timestamp.get(), duration.get(),
                                   type.get(), decode_timestamp.get(), decode_duration.get()});
  }();
  return codec_record("EncodedDataSample", {config.get(), packet.get()});
}

PyRef python_data_sample(const codecs::DataSample &sample) {
  PyRef value(to_python_value(sample.value));
  auto timestamp = python_fraction(sample.timestamp);
  auto duration = python_fraction(sample.duration);
  return codec_record("DataSample", {value.get(), timestamp.get(), duration.get()});
}

codecs::EncodedDataSample native_encoded_sample(PyObject *sample) {
  codecs::EncodedDataSample result;
  auto config = attr(sample, "config");
  if (config.get() != Py_None) {
    auto uri = attr(config.get(), "codec_uri");
    PyRef encoded(PyUnicode_AsUTF8String(uri.get()));
    if (!encoded.get())
      python_error("codec_uri");
    char *text;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(encoded.get(), &text, &size) < 0)
      python_error("codec_uri");
    result.config = codecs::DataConfig{
        std::string(text, size), native_bytes(config.get(), "codec_privdata")};
  }
  auto packet = attr(sample, "packet");
  if (packet.get() != Py_None) {
    auto *value = packet.get();
    auto type = attr(value, "type");
    auto packet_type = PyLong_AsLong(type.get());
    if (PyErr_Occurred())
      python_error("packet type");
    result.packet = Packet{
        native_bytes(value, "data"),
        native_fraction(value, "timestamp").value(),
        native_fraction(value, "duration"),
        static_cast<PacketType>(packet_type),
        native_fraction(value, "decode_timestamp"),
        native_fraction(value, "decode_duration")};
  }
  return result;
}

codecs::DataSample native_data_sample(PyObject *sample) {
  auto value = attr(sample, "value");
  return {python_value(value.get()), native_fraction(sample, "timestamp").value(),
          native_fraction(sample, "duration")};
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
  auto coroutine_type = module_type("types", "CoroutineType");
  auto is_coroutine = PyObject_IsInstance(result.get(), coroutine_type.get());
  if (is_coroutine < 0)
    python_error("flush coroutine");
  if (is_coroutine)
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
