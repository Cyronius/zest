// What the backend takes from Vulkan lives entirely in supports_op, the
// device type and the buffer type: the three things the scheduler reads to
// decide. So they're checked directly rather than inferred from a model run.
// Run with ZEST_MIN_BATCH and ZEST_MIN_MFLOP unset (the defaults).
//
// Traces: XDNA-SHARED-BUFT, XDNA-BATCH-GATE, XDNA-WORK-FLOOR, XDNA-NO-OFFLOAD-OP, XDNA-SIZE-POLICY,
//         XDNA-MODEL-WARNINGS

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int failures = 0;

static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) failures++;
}

// Whether this run is on the NPU (ctest's npu label) rather than host-only.
static bool xdna_npu_mode() {
    const char * h = getenv("ZEST_HOST_ONLY");
    return !(h && *h && strcmp(h, "0") != 0);
}

// A MUL_MAT of the given shape, without allocating any data.
static ggml_tensor * make_mul_mat(ggml_context * ctx, ggml_type wtype, int64_t k, int64_t n, int64_t batch) {
    ggml_tensor * a = ggml_new_tensor_2d(ctx, wtype, k, n);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, batch);
    return ggml_mul_mat(ctx, a, b);
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("XDNA0");
    if (dev == NULL) {
        fprintf(stderr, "XDNA0 device not registered - is GGML_BACKEND_PATH set?\n");
        return 2;
    }
    ggml_backend_dev_t vk = ggml_backend_dev_by_name("Vulkan0");
    if (vk == NULL) {
        fprintf(stderr, "Vulkan0 not registered - the backend works next to it\n");
        return 2;
    }

    check(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU,
          "device registers as an integrated GPU (llama.cpp ranks accelerators below every GPU)");
    check(ggml_backend_dev_buffer_type(dev) == ggml_backend_dev_buffer_type(vk),
          "its buffer type is Vulkan's (ops change hands with no copies)");
    check(ggml_backend_dev_supports_buft(dev, ggml_backend_dev_buffer_type(vk)),
          "it can read Vulkan's buffers");
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu && ggml_backend_dev_supports_buft(dev, ggml_backend_dev_buffer_type(cpu)),
          "it can read host buffers (so its pieces never need copied inputs, which skip waiting for Vulkan)");
    size_t free = 1, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    check(free == 0 && total > 0, "reports no free memory, so llama.cpp gives it no layers");

    ggml_init_params ip = { ggml_tensor_overhead() * 160, NULL, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t k = 2048, n = 2048;

    check(!ggml_backend_dev_supports_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_K, k, n, 1)),
          "batch 1 (reply generation) is not claimed");
    check(!ggml_backend_dev_supports_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_K, k, n, 512)),
          "batch 512 (llama.cpp's default chunk) is not claimed");
    check(!ggml_backend_dev_supports_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_K, k, n, 1023)),
          "batch 1023 is not claimed (below the default threshold of 1024)");
    check(ggml_backend_dev_supports_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_K, k, n, 1024)),
          "batch 1024, q4_K 2048x2048 is claimed");
    check(ggml_backend_dev_supports_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_0, k, n, 2048)),
          "batch 2048, q4_0 is claimed");

    // llama.cpp can attach a scale to a multiply's weight or to its input; the NPU path applies neither
    const auto scaled = [&](bool weight, bool input) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 2048);
        ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        return ggml_mul_mat_ext(ctx, a, b, weight ? s : NULL, input ? s : NULL);
    };
    check(ggml_backend_dev_supports_op(dev, scaled(false, false)), "a multiply without scales is claimed");
    check(!ggml_backend_dev_supports_op(dev, scaled(true, false)), "one with a scale for its weight is not");
    check(!ggml_backend_dev_supports_op(dev, scaled(false, true)), "nor one with a scale for its input");

    // 2*1024*64*1024 = 134 MFLOP, under the 256 MFLOP floor
    check(!ggml_backend_dev_supports_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_K, 1024, 64, 1024)),
          "a tiny matmul is not claimed even at a large batch");

    // attention's matmuls read keys from the cache through views, not weights
    {
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, 4 * n);
        ggml_tensor * view = ggml_view_2d(ctx, cache, k, n, cache->nb[1], 0);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1024);
        check(!ggml_backend_dev_supports_op(dev, ggml_mul_mat(ctx, view, b)),
              "a matmul whose left side is a view (a cache read, not a weight) is not claimed");
        ggml_tensor * computed = ggml_add(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n),
                                          ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n));
        check(!ggml_backend_dev_supports_op(dev, ggml_mul_mat(ctx, computed, b)),
              "a matmul whose left side is computed (not a weight) is not claimed");
        check(!ggml_backend_dev_supports_op(dev, computed), "other ops (ADD) are not claimed");
    }

    // Small ops next to our matmuls (block claiming, on the NPU only), except
    // those reading a same-shape tensor that may sit in host memory: ggml may
    // put the op's result in that tensor's memory, where Vulkan can't read it.
    {
        const bool npu = xdna_npu_mode();
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 2048);
        ggml_tensor * mm1 = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n), x);
        ggml_tensor * mm2 = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n), x);
        check(ggml_backend_dev_supports_op(dev, ggml_add(ctx, mm1, mm2)) == npu,
              npu ? "an ADD of two claimed matmuls is claimed (block claiming)"
                  : "an ADD of two claimed matmuls is not claimed (no block claiming off the NPU)");
        ggml_tensor * emb = ggml_get_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, 32000),
                                          ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2048));
        check(!ggml_backend_dev_supports_op(dev, ggml_add(ctx, emb, mm1)),
              "an ADD of a claimed matmul and the token embeddings (GET_ROWS) is not claimed");
        check(!ggml_backend_dev_supports_op(dev, ggml_add(ctx, mm1, emb)),
              "... in either order");
        ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 2048);
        ggml_set_input(in);
        check(!ggml_backend_dev_supports_op(dev, ggml_add(ctx, in, mm1)),
              "an ADD of a claimed matmul and a graph input is not claimed");

        // the steps Gemma, Granite, Phi and Qwen2.5 use (XDNA-SIZE-POLICY)
        ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        check(ggml_backend_dev_supports_op(dev, ggml_add(ctx, mm1, bias)) == npu,
              npu ? "an ADD of a bias row to a claimed matmul is claimed" : "... not claimed off the NPU");
        ggml_tensor * made = ggml_scale(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n), 2.0f);
        check(!ggml_backend_dev_supports_op(dev, ggml_add(ctx, mm1, made)),
              "an ADD of a computed row (not a kept leaf) is not claimed");
        check(ggml_backend_dev_supports_op(dev, ggml_scale(ctx, mm1, 0.25f)) == npu,
              npu ? "a SCALE of a claimed matmul is claimed" : "... not claimed off the NPU");
        check(ggml_backend_dev_supports_op(dev, ggml_geglu_split(ctx, mm1, mm2)) == npu,
              npu ? "a GeGLU of two claimed matmuls is claimed" : "... not claimed off the NPU");
        ggml_tensor * fused = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, 2 * n), x);
        check(ggml_backend_dev_supports_op(dev, ggml_swiglu(ctx, fused)) == npu,
              npu ? "a SwiGLU on one claimed matmul holding gate and up is claimed" : "... not claimed off the NPU");
    }

    // A mixture-of-experts model's expert step is a MUL_MAT_ID, which the NPU
    // can't run. The user asked for the NPU, so seeing one only costs us that
    // op: the model's ordinary matmuls are still claimed, and the backend
    // warns instead of handing the whole model back.
    {
        ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, k, n, 8);
        ggml_tensor * rows    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, 2048);
        ggml_tensor * ids     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 2048);
        check(!ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx, experts, rows, ids)),
              "the expert step (MUL_MAT_ID) is not claimed");
        check(ggml_backend_dev_supports_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_0, k, n, 2048)),
              "... and an ordinary matmul is still claimed afterwards (we warn, we don't give up the model)");
    }

    // offload_op is deliberately absent: that path copies the weight per op.
    check(!ggml_backend_dev_offload_op(dev, make_mul_mat(ctx, GGML_TYPE_Q4_K, k, n, 2048)),
          "offload_op never claims an op (no per-op weight copies)");

    ggml_free(ctx);

    printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
