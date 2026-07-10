/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1122
 * Dataset record id: teacher::codenet_27a995f9ea521aac_variant_a::grounded_direct_v1
 * sample_id: codenet_27a995f9ea521aac_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
long long count_strided_k_sum(const int *values, int n, int stride, int k, int target, long long *workspace) {
    if (values == 0 || workspace == 0 || n <= 0 || stride <= 0 || k < 0 || target < 0) return 0;

    int candidates = (n + stride - 1) / stride;
    if (k > candidates) return 0;

    int width = target + 1;
    int total = (k + 1) * width;
    for (int i = 0; i < total; ++i) workspace[i] = 0;
    workspace[0] = 1;

    for (int idx = 0; idx < n; idx += stride) {
        int v = values[idx];
        if (v < 0 || v > target) continue;

        for (int depth = k; depth >= 1; --depth) {
            long long *cur = workspace + depth * width;
            long long *prev = cur - width;

            for (int s = target; s >= v; --s) {
                long long add = prev[s - v];
                if (add != 0) cur[s] += add;
            }
        }
    }

    return workspace[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_k_sum(const int *values, int n, int stride, int k, int target, long long *workspace)
{
    if (values == 0 || workspace == 0 || n <= 0 || stride <= 0 || k < 0 || target < 0) return 0;

    int candidates = (n + stride - 1) / stride;
    if (k > candidates) return 0;

    int width = target + 1;
    int total = (k + 1) * width;

    int z = 0;
    while (z < total) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total - z));
        vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(workspace + z), zeros, vl);
        z += (int)vl;
    }
    workspace[0] = 1;

    for (int idx = 0; idx < n; idx += stride) {
        int v = values[idx];
        if (v < 0 || v > target) continue;

        int len = target - v + 1;
        for (int depth = k; depth >= 1; --depth) {
            long long *cur = workspace + depth * width;
            long long *prev = cur - width;
            long long *cur_shift = cur + v;

            int s = 0;
            while (s < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - s));
                vint64m1_t addv = __riscv_vle64_v_i64m1((const int64_t *)(prev + s), vl);
                vint64m1_t curv = __riscv_vle64_v_i64m1((const int64_t *)(cur_shift + s), vl);
                vint64m1_t sumv = __riscv_vadd_vv_i64m1(curv, addv, vl);
                __riscv_vse64_v_i64m1((int64_t *)(cur_shift + s), sumv, vl);
                s += (int)vl;
            }
        }
    }

    return workspace[k * width + target];
}
