// CPU-only MusicCoCa for background prompt changes. No Python runtime.
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
using namespace std;
#define TRY(expr)                                                              \
  do {                                                                         \
    auto rc = (expr);                                                          \
    if (rc != kLiteRtStatusOk)                                                 \
      throw runtime_error(string(#expr) + " status " + to_string(rc));         \
  } while (0)
struct Tensor {
  void *data;
  size_t count;
  LiteRtElementType type;
};
struct Host {
  LiteRtEnvironment env = nullptr;
  LiteRtOptions opt = nullptr;
  ~Host() {
    if (opt)
      LiteRtDestroyOptions(opt);
    if (env)
      LiteRtDestroyEnvironment(env);
  }
  void init() {
    TRY(LiteRtCreateEnvironment(0, nullptr, &env));
    TRY(LiteRtCreateOptions(&opt));
    TRY(LiteRtSetOptionsHardwareAccelerators(opt, kLiteRtHwAcceleratorCpu));
  }
};
struct Net {
  LiteRtModel model = nullptr;
  LiteRtCompiledModel code = nullptr;
  LiteRtSignature sig = nullptr;
  vector<LiteRtTensorBuffer> in, out;
  ~Net() {
    for (auto buf : in)
      LiteRtDestroyTensorBuffer(buf);
    for (auto buf : out)
      LiteRtDestroyTensorBuffer(buf);
    if (code)
      LiteRtDestroyCompiledModel(code);
    if (model)
      LiteRtDestroyModel(model);
  }
  void bind(Host &h, Tensor t, bool input) {
    auto &vec = input ? in : out;
    auto i = vec.size();
    LiteRtTensor tensor = nullptr;
    if (input)
      TRY(LiteRtGetSignatureInputTensorByIndex(sig, i, &tensor));
    else
      TRY(LiteRtGetSignatureOutputTensorByIndex(sig, i, &tensor));
    LiteRtRankedTensorType type{};
    TRY(LiteRtGetRankedTensorType(tensor, &type));
    size_t left = t.count;
    if (type.element_type != t.type || type.layout.rank > 8 ||
        type.layout.has_strides)
      throw runtime_error("MusicCoCa type mismatch");
    for (unsigned k = 0; k < type.layout.rank; k++) {
      auto n = type.layout.dimensions[k];
      if (n <= 0 || left % n)
        throw runtime_error("MusicCoCa tensor dimension mismatch");
      left /= n;
    }
    if (left != 1)
      throw runtime_error("MusicCoCa tensor size mismatch");
    LiteRtTensorBufferRequirements req = nullptr;
    if (input)
      TRY(LiteRtGetCompiledModelInputBufferRequirements(code, 0, i, &req));
    else
      TRY(LiteRtGetCompiledModelOutputBufferRequirements(code, 0, i, &req));
    LiteRtTensorBuffer b = nullptr;
    TRY(LiteRtCreateManagedTensorBufferFromRequirements(h.env, &type, req, &b));
    vec.push_back(b);
    if (input) {
      void *addr = nullptr;
      TRY(LiteRtLockTensorBuffer(b, &addr, kLiteRtTensorBufferLockModeWrite));
      memcpy(addr, t.data, 4 * t.count);
      TRY(LiteRtUnlockTensorBuffer(b));
    }
  }
  void run(Host &h, const string &path, initializer_list<Tensor> inputs,
           Tensor output) {
    TRY(LiteRtCreateModelFromFile(h.env, path.c_str(), &model));
    TRY(LiteRtGetModelSignature(model, 0, &sig));
    TRY(LiteRtCreateCompiledModel(h.env, model, h.opt, &code));
    in.reserve(inputs.size());
    out.reserve(1);
    for (auto t : inputs)
      bind(h, t, true);
    bind(h, output, false);
    TRY(LiteRtRunCompiledModel(code, 0, in.size(), in.data(), 1, out.data()));
    void *addr = nullptr;
    TRY(LiteRtLockTensorBuffer(out[0], &addr, kLiteRtTensorBufferLockModeRead));
    memcpy(output.data, addr, 4 * output.count);
    TRY(LiteRtUnlockTensorBuffer(out[0]));
  }
};
void normalize(float *a) {
  double norm = 0;
  for (int i = 0; i < 768; i++)
    norm += double(a[i]) * a[i];
  if (!(norm > 0) || !isfinite(norm))
    throw runtime_error("Invalid embedding");
  float scale = sqrt(norm);
  for (int i = 0; i < 768; i++)
    a[i] /= scale;
}
} // namespace
extern "C" int mrt_style(const char *base, int32_t *ids, float *pads,
                         float *noise, float *emb, int32_t *codes, char *error,
                         size_t len) {
  try {
    Host h;
    h.init();
    string dir = string(base) + "/";
    float raw[768];
    constexpr auto F = kLiteRtElementTypeFloat32;
    constexpr auto I = kLiteRtElementTypeInt32;
    Net().run(h, dir + "text_encoder.tflite", {{ids, 128, I}, {pads, 128, F}},
              {raw, 768, F});
    Net().run(h, dir + "mapper.tflite", {{raw, 768, F}, {noise, 768, F}},
              {emb, 768, F});
    normalize(emb);
    float q[768];
    memcpy(q, emb, sizeof q);
    normalize(q);
    Net().run(h, dir + "pretrained_vector_quantizer.tflite", {{q, 768, F}},
              {codes, 12, I});
    return 0;
  } catch (const exception &e) {
    snprintf(error, len, "%s", e.what());
    return -1;
  }
}
