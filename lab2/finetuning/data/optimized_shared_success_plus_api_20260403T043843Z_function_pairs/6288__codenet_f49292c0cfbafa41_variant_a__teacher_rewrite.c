/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6288
 * Dataset record id: teacher::codenet_f49292c0cfbafa41_variant_a::whitelist_strict_v1
 * sample_id: codenet_f49292c0cfbafa41_variant_a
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
long long update_strided_state_and_reduce(const int *input, int *state, int count, int stride, int threshold, int decay) {
    if (!input || !state || count <= 0 || stride <= 0 || decay < 0) {
        return 0;
    }

    long long total = 0;
    for (int i = 0; i < count; ++i) {
        int idx = i * stride;
        int x = input[idx];
        int s = state[idx];

        if (x > threshold) {
            s += (x - threshold);
        } else if (s > decay) {
            s -= decay;
        } else {
            s = 0;
        }

        state[idx] = s;
        total += (long long)s;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

long long update_strided_state_and_reduce(const int *input, int *state, int count, int stride, int threshold, int decay)
{
    if (!input || !state || count <= 0 || stride <= 0 || decay < 0) {
        return 0;
    }

    const size_t ustride = (size_t)stride;
    const ptrdiff_t bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t total = (size_t)count;
    size_t vl = __riscv_vsetvl_e32m1(total);

    size_t vec_iters = total / vl;
    size_t rem = total - vec_iters * vl;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    const vuint32m1_t vdecay_u = __riscv_vmv_v_x_u32m1((uint32_t)decay, vl);

    for (size_t t = 0; t < vec_iters; ++t) {
        size_t base_i = t * vl;
        size_t base_idx = base_i * ustride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(input + base_idx), bstride, vl);
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(state + base_idx), bstride, vl);

        vbool32_t mx = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);

        vuint32m1_t vxu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        vuint32m1_t vsu = __riscv_vreinterpret_v_i32m1_u32m1(vs);

        vuint32m1_t vthr_u = __riscv_vmv_v_x_u32m1((uint32_t)threshold, vl);
        vuint32m1_t vdx_u = __riscv_vsub_vv_u32m1(vxu, vthr_u, vl);
        vuint32m1_t sadd_u = __riscv_vadd_vv_u32m1(vsu, vdx_u, vl);
        vint32m1_t vs_add = __riscv_vreinterpret_v_u32m1_i32m1(sadd_u);

        vbool32_t ms = __riscv_vmsgt_vx_i32m1_b32(vs, decay, vl);
        vuint32m1_t ssub_u = __riscv_vsub_vv_u32m1(vsu, vdecay_u, vl);
        vint32m1_t vs_sub = __riscv_vreinterpret_v_u32m1_i32m1(ssub_u);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vs_else = __riscv_vmerge_vvm_i32m1(vzero, vs_sub, ms, vl);

        vint32m1_t vs_new = __riscv_vmerge_vvm_i32m1(vs_else, vs_add, mx, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(state + base_idx), bstride, vs_new, vl);

        vint64m2_t vs64 = __riscv_vwcvt_x_x_v_i64m2(vs_new, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vs64, vl);
    }

    long long tail_sum = 0;
    if (rem) {
        size_t base_i = vec_iters * vl;
        for (size_t k = 0; k < rem; ++k) {
            size_t i = base_i + k;
            size_t idx = i * ustride;
            int x = input[idx];
            int s = state[idx];

            if (x > threshold) {
                s += (x - threshold);
            } else if (s > decay) {
                s -= decay;
            } else {
                s = 0;
            }

            state[idx] = s;
            tail_sum += (long long)s;
        }
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl);
    long long vec_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    return vec_sum + tail_sum;
}
