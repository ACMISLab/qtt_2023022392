/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2762
 * Dataset record id: teacher::codenet_661b799eff510025_variant_a::grounded_direct_v1
 * sample_id: codenet_661b799eff510025_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int build_stride_imbalance(const int *values, int n, int stride, int *delta_out)
{
    if (values == 0 || delta_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long total = 0;
    for (int i = 0; i < n; i += stride) {
        total += *(values + i);
    }

    long left = 0;
    int triggered = 0;
    int out_idx = 0;

    for (int i = 0; i < n; i += stride) {
        int cur = *(values + i);
        left += cur;
        long right = total - left;

        if (left >= right) {
            delta_out[out_idx] = (int)(left - right);
            triggered++;
        } else {
            int next = (i + stride < n) ? *(values + i + stride) : cur;
            delta_out[out_idx] = (next < cur) ? (cur - next) : 0;
        }

        out_idx++;
    }

    return triggered;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_imbalance(const int *values, int n, int stride, int *delta_out)
{
    if (values == 0 || delta_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (int)(((long long)n + (long long)stride - 1) / (long long)stride);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);
        vint64m2_t vw = __riscv_vwadd_vx_i64m2(vs, 0, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vw, vl);
        idx += (int)vl;
    }
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    long total = (long)__riscv_vmv_x_s_i64m1_i64(vtotal);

    long left = 0;
    int triggered = 0;
    int out_idx = 0;
    for (int i = 0; i < n; i += stride) {
        int cur = *(values + i);
        left += (long)cur;
        long right = total - left;

        if (left >= right) {
            delta_out[out_idx] = (int)(left - right);
            triggered++;
        } else {
            int next = (i + stride < n) ? *(values + i + stride) : cur;
            delta_out[out_idx] = (next < cur) ? (cur - next) : 0;
        }
        out_idx++;
    }

    return triggered;
}
