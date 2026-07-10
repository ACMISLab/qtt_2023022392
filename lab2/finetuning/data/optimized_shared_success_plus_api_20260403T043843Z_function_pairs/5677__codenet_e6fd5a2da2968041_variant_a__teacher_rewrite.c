/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5677
 * Dataset record id: teacher::codenet_e6fd5a2da2968041_variant_a::grounded_direct_v1
 * sample_id: codenet_e6fd5a2da2968041_variant_a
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
int stride_clamped_prefix_sum(const int *input, int n, int stride, int clamp, int *prefix_out, int *clamp_hits) {
    if (input == 0 || prefix_out == 0 || clamp_hits == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (clamp < 0) {
        clamp = -clamp;
    }

    int sum = 0;
    int hits = 0;
    for (int i = 0, idx = 0; i < n; ++i, idx += stride) {
        int v = input[idx];
        if (v > clamp) {
            v = clamp;
            hits += 1;
        } else if (v < -clamp) {
            v = -clamp;
            hits += 1;
        }
        sum += v;
        prefix_out[i] = sum;
    }

    *clamp_hits = hits;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_clamped_prefix_sum(const int *input, int n, int stride, int clamp, int *prefix_out, int *clamp_hits)
{
    if (input == 0 || prefix_out == 0 || clamp_hits == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (clamp < 0) {
        clamp = -clamp;
    }

    int sum = 0;
    int hits = 0;

    const int neg_clamp = -clamp;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base_in = (const int32_t *)input + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base_in, byte_stride, vl);

        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vs, (int32_t)clamp, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vs, (int32_t)neg_clamp, vl);
        hits += (int)__riscv_vcpop_m_b32(m_hi, vl);
        hits += (int)__riscv_vcpop_m_b32(m_lo, vl);

        vint32m1_t vclamped = __riscv_vmin_vx_i32m1(vs, (int32_t)clamp, vl);
        vclamped = __riscv_vmax_vx_i32m1(vclamped, (int32_t)neg_clamp, vl);

        vint32m1_t vprefix = vclamped;
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t step = 1; step < vl; step <<= 1) {
            const vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vprefix, step, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vshift, vl);
        }
        vprefix = __riscv_vadd_vx_i32m1(vprefix, sum, vl);

        __riscv_vse32_v_i32m1((int32_t *)(prefix_out + i), vprefix, vl);
        const vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vprefix, vl - 1, vl);
        sum = __riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
    }

    *clamp_hits = hits;
    return sum;
}
