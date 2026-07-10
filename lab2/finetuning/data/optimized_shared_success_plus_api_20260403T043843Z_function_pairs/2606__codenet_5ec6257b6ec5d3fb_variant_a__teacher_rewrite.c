/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2606
 * Dataset record id: teacher::codenet_5ec6257b6ec5d3fb_variant_a::grounded_direct_v1
 * sample_id: codenet_5ec6257b6ec5d3fb_variant_a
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
int count_target_from_strided_pairs(const int *x, int len, int stride, int bias, int target, int *accum)
{
    int c, d;
    int hits = 0;

    if (stride <= 0 || len <= 0) {
        return 0;
    }

    for (c = 0; c < len; ++c) {
        accum[c] = 0;
    }

    for (c = 0; c + stride < len; ++c) {
        int left = x[c] + x[c + stride] + bias;
        for (d = c + 1; d + stride < len; d += stride) {
            int s = left + x[d] + x[d + stride];
            if (s == target) {
                accum[c] += 1;
                accum[d] += 1;
                hits++;
            } else if (s < target) {
                accum[c] -= 1;
            } else {
                accum[d] -= 1;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_from_strided_pairs(const int *x, int len, int stride, int bias, int target, int *accum)
{
    int hits = 0;

    if (stride <= 0 || len <= 0) {
        return 0;
    }

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(accum + i, vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int c = 0; c + stride < len; ++c) {
        int left = x[c] + x[c + stride] + bias;

        int max_d = len - stride - 1;
        int d0 = c + 1;
        if (d0 > max_d) {
            continue;
        }

        int count = (max_d - d0) / stride + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        size_t vec_end = ((size_t)count / vl) * vl;

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vacc_hits = vzero;
        vint32m1_t vacc_dc = vzero;

        int base_d = d0;
        size_t processed = 0;
        for (; processed < vec_end; processed += vl, base_d += (int)vl * stride) {
            vint32m1_t vx0 = __riscv_vlse32_v_i32m1((const int32_t *)(x + base_d), byte_stride, vl);
            vint32m1_t vx1 = __riscv_vlse32_v_i32m1((const int32_t *)(x + base_d + stride), byte_stride, vl);
            vint32m1_t vs = __riscv_vadd_vv_i32m1(vx0, vx1, vl);
            vs = __riscv_vadd_vx_i32m1(vs, left, vl);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, target, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, target, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, target, vl);

            vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, m_eq, vl);
            vint32m1_t vlt = __riscv_vmerge_vvm_i32m1(vzero, vone, m_lt, vl);
            vint32m1_t vgt = __riscv_vmerge_vvm_i32m1(vzero, vone, m_gt, vl);

            vacc_hits = __riscv_vadd_vv_i32m1(vacc_hits, vhit, vl);
            vint32m1_t vdc = __riscv_vsub_vv_i32m1(vhit, vlt, vl);
            vacc_dc = __riscv_vadd_vv_i32m1(vacc_dc, vdc, vl);

            vint32m1_t vacc_d = __riscv_vlse32_v_i32m1((const int32_t *)(accum + base_d), byte_stride, vl);
            vint32m1_t vddelta = __riscv_vsub_vv_i32m1(vhit, vgt, vl);
            vacc_d = __riscv_vadd_vv_i32m1(vacc_d, vddelta, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(accum + base_d), byte_stride, vacc_d, vl);
        }

        vint32m1_t vres_hits = __riscv_vredsum_vs_i32m1_i32m1(vacc_hits, vzero, vl);
        vint32m1_t vres_dc = __riscv_vredsum_vs_i32m1_i32m1(vacc_dc, vzero, vl);
        hits += __riscv_vmv_x_s_i32m1_i32(vres_hits);
        accum[c] += __riscv_vmv_x_s_i32m1_i32(vres_dc);

        for (int t = (int)processed; t < count; ++t) {
            int d = d0 + t * stride;
            int s = left + x[d] + x[d + stride];
            if (s == target) {
                accum[c] += 1;
                accum[d] += 1;
                hits += 1;
            } else if (s < target) {
                accum[c] -= 1;
            } else {
                accum[d] -= 1;
            }
        }
    }

    return hits;
}
