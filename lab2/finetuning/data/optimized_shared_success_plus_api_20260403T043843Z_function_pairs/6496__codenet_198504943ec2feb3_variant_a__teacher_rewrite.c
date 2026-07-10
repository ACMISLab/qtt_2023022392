/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6496
 * Dataset record id: teacher::codenet_198504943ec2feb3_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_198504943ec2feb3_variant_a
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
int reduce_stride_conditional(const int *input, int *state, int length, int stride, int threshold)
{
    if (!input || !state || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total = 0;
    for (int i = 0; i < length; ++i) {
        state[i] = 0;
    }

    for (int i = 0; i < length; ++i) {
        int idx = (i * stride) % length;
        int v = input[idx];

        if (v > threshold) {
            state[idx] += threshold;
        } else if (v < -threshold) {
            state[idx] -= threshold;
        } else {
            state[idx] += v;
        }

        total += state[idx];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_conditional(const int *input, int *state, int length, int stride, int threshold)
{
    if (!input || !state || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < length;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        __riscv_vse32_v_i32m1(state + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    int a = length;
    int b = stride;
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }

    int g = a;
    if (g <= 0) {
        g = 1;
    }

    int count = length / g;
    long long factor = (long long)g * (long long)(g + 1) / 2LL;
    int neg_threshold = -threshold;

    ptrdiff_t byte_stride_g = (ptrdiff_t)g * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int32_t *base_in = (const int32_t *)(input + (ptrdiff_t)k * (ptrdiff_t)g);
        vint32m1_t vin = __riscv_vlse32_v_i32m1(base_in, byte_stride_g, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vin, neg_threshold, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vin, threshold, vl);

        vint32m1_t vdelta = vin;
        vdelta = __riscv_vmerge_vxm_i32m1(vdelta, neg_threshold, m_lt, vl);
        vdelta = __riscv_vmerge_vxm_i32m1(vdelta, threshold, m_gt, vl);

        vint32m1_t vstate = (g == 1) ? vdelta : __riscv_vmul_vx_i32m1(vdelta, g, vl);
        int32_t *base_st = (int32_t *)(state + (ptrdiff_t)k * (ptrdiff_t)g);
        __riscv_vsse32_v_i32m1(base_st, byte_stride_g, vstate, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);
        k += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int sum_delta = __riscv_vmv_x_s_i32m1_i32(vred);
    long long total64 = (long long)sum_delta * factor;
    return (int)total64;
}
