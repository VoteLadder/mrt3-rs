// Single-device runtime for locally built XLA CUDA programs. No libpython.
#include "pjrt_c_api.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;
using Buf = PJRT_Buffer *;
#define ARGS(T, x)                                                             \
  PJRT_##T##_Args x{};                                                         \
  x.struct_size = PJRT_##T##_Args_STRUCT_SIZE
#define CALL(T, x) check(api->PJRT_##T(&x), #T)
const PJRT_Api *api = nullptr;
void check(PJRT_Error *e, const char *op) {
  if (!e)
    return;
  ARGS(Error_Message, m);
  m.error = e;
  api->PJRT_Error_Message(&m);
  string msg(m.message, m.message_size);
  ARGS(Error_Destroy, d);
  d.error = e;
  api->PJRT_Error_Destroy(&d);
  throw runtime_error(string(op) + ": " + msg);
}
void release(Buf b) {
  if (b) {
    ARGS(Buffer_Destroy, d);
    d.buffer = b;
    auto e = api->PJRT_Buffer_Destroy(&d);
    if (e) {
      ARGS(Error_Destroy, x);
      x.error = e;
      api->PJRT_Error_Destroy(&x);
    }
  }
}
void wait_for(PJRT_Event *e) {
  if (!e)
    return;
  ARGS(Event_Await, a);
  a.event = e;
  auto status = api->PJRT_Event_Await(&a);
  ARGS(Event_Destroy, d);
  d.event = e;
  CALL(Event_Destroy, d);
  check(status, "GPU completion");
}
struct Client {
  PJRT_Client *c = nullptr;
  PJRT_Device *gpu = nullptr;
  void init(const char *plugin) {
    static mutex init_lock;
    lock_guard<mutex> guard(
        init_lock); // startup only, never on a stream or frame callback
    if (!api) {
      void *library = dlopen(plugin, RTLD_NOW | RTLD_LOCAL);
      if (!library)
        throw runtime_error(dlerror());
      auto get =
          reinterpret_cast<const PJRT_Api *(*)()>(dlsym(library, "GetPjrtApi"));
      if (!get)
        throw runtime_error(dlerror());
      auto table = get();
      if (!table || table->pjrt_api_version.major_version != 0 ||
          table->struct_size <
              PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Buffer_ToHostBuffer))
        throw runtime_error("Unsupported PJRT API");
      api = table;
      ARGS(Plugin_Initialize, p);
      try {
        CALL(Plugin_Initialize, p);
      } catch (...) {
        api = nullptr;
        throw;
      }
    }
    ARGS(Client_Create, a);
    CALL(Client_Create, a);
    c = a.client;
    ARGS(Client_AddressableDevices, b);
    b.client = c;
    CALL(Client_AddressableDevices, b);
    if (b.num_addressable_devices != 1)
      throw runtime_error("Select one GPU by UUID with CUDA_VISIBLE_DEVICES");
    gpu = b.addressable_devices[0];
  }
  ~Client() {
    if (c) {
      ARGS(Client_Destroy, d);
      d.client = c;
      auto e = api->PJRT_Client_Destroy(&d);
      if (e)
        fprintf(stderr, "PJRT client cleanup failed\n");
    }
  }
  Buf upload(const void *data, PJRT_Buffer_Type type, const int64_t *dims,
             size_t rank) {
    ARGS(Client_BufferFromHostBuffer, a);
    a.client = c;
    a.device = gpu;
    a.data = data;
    a.type = type;
    a.dims = dims;
    a.num_dims = rank;
    a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    CALL(Client_BufferFromHostBuffer, a);
    wait_for(a.done_with_host_buffer);
    return a.buffer;
  }
};
struct Type {
  const char *name;
  PJRT_Buffer_Type type;
  size_t bytes;
};
const Type types[] = {{"bool", PJRT_Buffer_Type_PRED, 1},
                      {"int32", PJRT_Buffer_Type_S32, 4},
                      {"int16", PJRT_Buffer_Type_S16, 2},
                      {"uint32", PJRT_Buffer_Type_U32, 4},
                      {"float32", PJRT_Buffer_Type_F32, 4},
                      {"bfloat16", PJRT_Buffer_Type_BF16, 2},
                      {"float16", PJRT_Buffer_Type_F16, 2},
                      {"complex64", PJRT_Buffer_Type_C64, 8},
                      {"int8", PJRT_Buffer_Type_S8, 1},
                      {"uint8", PJRT_Buffer_Type_U8, 1}};
struct Graph {
  PJRT_LoadedExecutable *program = nullptr;
  vector<Buf> args, out, initial;
  vector<int64_t> protect;
  size_t np = 0, ns = 0, bytes = 0;
  ~Graph() {
    reset();
    for (auto b : args)
      release(b);
    for (auto b : out)
      release(b);
    if (program) {
      ARGS(LoadedExecutable_Destroy, d);
      d.executable = program;
      auto e = api->PJRT_LoadedExecutable_Destroy(&d);
      if (e)
        fprintf(stderr, "PJRT program cleanup failed\n");
    }
  }
  void reset() {
    for (size_t i = 0; i < initial.size(); ++i) {
      auto &b = args[np + i];
      if (b != initial[i])
        release(b);
      b = initial[i];
    }
  }
  void load(Client &dev, const string &dir, size_t in_bytes, size_t out_bytes) {
    ifstream file(dir + "/pjrt.bin", ios::binary);
    if (!file)
      throw runtime_error("Missing " + dir + "/pjrt.bin");
    string blob((istreambuf_iterator<char>(file)), {});
    ARGS(Executable_DeserializeAndLoad, a);
    a.client = dev.c;
    a.serialized_executable = blob.data();
    a.serialized_executable_size = blob.size();
    CALL(Executable_DeserializeAndLoad, a);
    program = a.loaded_executable;
    ifstream desc(dir + "/layout.txt");
    ifstream data(dir + "/buffers.bin", ios::binary);
    size_t inputs;
    string magic;
    if (!(desc >> magic >> np >> ns >> inputs >> bytes) || magic != "MRT3X1" ||
        np > 10000 || ns > 10000 || inputs != in_bytes || bytes != out_bytes)
      throw runtime_error("Bad graph layout: " + dir);
    ARGS(LoadedExecutable_GetExecutable, e);
    e.loaded_executable = program;
    CALL(LoadedExecutable_GetExecutable, e);
    ARGS(Executable_NumOutputs, n);
    n.executable = e.executable;
    CALL(Executable_NumOutputs, n);
    ARGS(Executable_Destroy, d);
    d.executable = e.executable;
    CALL(Executable_Destroy, d);
    if (n.num_outputs != ns + 1)
      throw runtime_error("State size mismatch");
    vector<char> tmp;
    args.resize(np + ns + 1);
    out.resize(ns + 1);
    for (size_t i = 0; i < np + ns; ++i) {
      size_t count, rank;
      string dtype;
      int64_t dims[12];
      if (!(desc >> dtype >> count >> rank) || rank > 12 ||
          count > (1ull << 31))
        throw runtime_error("Invalid tensor layout");
      auto it = find_if(begin(types), end(types),
                        [&](auto t) { return t.name == dtype; });
      if (it == end(types))
        throw runtime_error("Unsupported dtype " + dtype);
      size_t size = it->bytes;
      for (size_t k = 0; k < rank; k++) {
        if (!(desc >> dims[k]) || dims[k] < 0 ||
            uint64_t(dims[k]) > (1ull << 31) / max(size, size_t(1)))
          throw runtime_error("Invalid tensor dimension");
        size *= dims[k];
      }
      if (size != count)
        throw runtime_error("Wrong tensor byte count");
      tmp.resize(max(size_t(1), count));
      if (!data.read(tmp.data(), count))
        throw runtime_error("Short read: " + dir);
      args[i] = dev.upload(tmp.data(), it->type, dims, rank);
    }
    initial.assign(args.begin() + np, args.begin() + np + ns);
    for (size_t i = 0; i < ns; i++)
      protect.push_back(np + i);
  }
  void run(Buf input, void *result) {
    args.back() = input;
    auto in = args.data(), dest = out.data();
    PJRT_ExecuteOptions opts{};
    opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    // Preserve the initial state only on the first step after a reset.
    if (ns && args[np] == initial.front()) {
      opts.non_donatable_input_indices = protect.data();
      opts.num_non_donatable_input_indices = protect.size();
    }
    ARGS(LoadedExecutable_Execute, a);
    a.executable = program;
    a.options = &opts;
    a.argument_lists = &in;
    a.num_devices = 1;
    a.num_args = args.size();
    a.output_lists = &dest;
    CALL(LoadedExecutable_Execute, a);
    ARGS(Buffer_ToHostBuffer, b);
    b.src = out[0];
    b.dst = result;
    b.dst_size = bytes;
    CALL(Buffer_ToHostBuffer, b);
    wait_for(b.event);
    if (b.dst_size != bytes)
      throw runtime_error("Unexpected result size");
    release(args.back());
    args.back() = nullptr;
    release(out[0]);
    out[0] = nullptr;
    for (size_t i = 0; i < ns; i++) {
      if (args[np + i] != initial[i])
        release(args[np + i]);
      args[np + i] = out[i + 1];
      out[i + 1] = nullptr;
    }
  }
};
struct Runtime {
  Client dev;
  Graph enc, gen;
};
thread_local char last[2048];
void error(const exception &e) { snprintf(last, sizeof last, "%s", e.what()); }
} // namespace
extern "C" const char *mrt_error() { return last; }
extern "C" Runtime *mrt_new(const char *plugin, const char *path) {
  try {
    auto r = make_unique<Runtime>();
    r->dev.init(plugin);
    r->enc.load(r->dev, string(path) + "/encode", 15360, 32);
    r->gen.load(r->dev, string(path) + "/generate", 96, 7704);
    return r.release();
  } catch (const exception &e) {
    error(e);
    return nullptr;
  }
}
extern "C" void mrt_free(Runtime *r) { delete r; }
extern "C" int mrt_memory(Runtime *r, int64_t *values) {
  try {
    if (api->struct_size <
            PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Device_MemoryStats) ||
        !api->PJRT_Device_MemoryStats)
      return -1;
    ARGS(Device_MemoryStats, s);
    s.device = r->dev.gpu;
    CALL(Device_MemoryStats, s);
    values[0] = s.bytes_in_use;
    values[1] = s.peak_bytes_in_use_is_set ? s.peak_bytes_in_use : -1;
    values[2] = s.pool_bytes_is_set ? s.pool_bytes : -1;
    return 0;
  } catch (const exception &e) {
    error(e);
    return -1;
  }
}
extern "C" void mrt_reset(Runtime *r) {
  r->enc.reset();
  r->gen.reset();
}
extern "C" int mrt_encode(Runtime *r, const float *input, int32_t *codes) {
  try {
    int64_t dims[] = {1920, 2};
    r->enc.run(r->dev.upload(input, PJRT_Buffer_Type_F32, dims, 2), codes);
    return 0;
  } catch (const exception &e) {
    error(e);
    return -1;
  }
}
extern "C" int mrt_generate(Runtime *r, const int32_t *cond, int16_t *pcm) {
  try {
    int64_t dims[] = {24};
    r->gen.run(r->dev.upload(cond, PJRT_Buffer_Type_S32, dims, 1), pcm);
    return 0;
  } catch (const exception &e) {
    error(e);
    return -1;
  }
}
