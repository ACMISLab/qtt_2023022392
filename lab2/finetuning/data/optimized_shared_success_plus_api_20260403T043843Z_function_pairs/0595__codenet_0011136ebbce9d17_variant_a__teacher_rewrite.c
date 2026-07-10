/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0595
 * Dataset record id: teacher::codenet_0011136ebbce9d17_variant_a::spill_safe_v1
 * sample_id: codenet_0011136ebbce9d17_variant_a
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
int smooth_strided_multiples(int *active, int *samples, int length, int stride, int cutoff)
{
    int i, j;
    int total_reduction = 0;

    if (active == 0 || samples == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 1; i < length; ++i) {
        int self_idx = i * stride;
        if (active[i] && samples[self_idx] > cutoff) {
            int delta = samples[self_idx] - cutoff;
            total_reduction += delta;

            for (j = i + i; j < length; j += i) {
                int idx = j * stride;
                if (samples[idx] > delta) {
                    samples[idx] -= delta;
                } else {
                    samples[idx] = 0;
                    active[j] = 0;
                }
            }
        } else {
            active[i] = 0;
        }
    }

    return total_reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_strided_multiples(int *active, int *samples, int length, int stride, int cutoff)
{
    int i, j;
    int total_reduction = 0;

    if (active == 0 || samples == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 1; i < length; ++i) {
        int self_idx = i * stride;
        if (active[i] && samples[self_idx] > cutoff) {
            int delta = samples[self_idx] - cutoff;
            total_reduction += delta;

            j = i + i;
            if (j < length) {
                ptrdiff_t samp_byte_stride = (ptrdiff_t)i * (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
                ptrdiff_t act_byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
                while (j < length) {
                    int remaining = ((length - 1) - j) / i + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    int *samp_ptr = samples + j * stride;
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(samp_ptr, samp_byte_stride, vl);
                    vint32m1_t vclamped = __riscv_vmax_vx_i32m1(vs, delta, vl);
                    vint32m1_t vout = __riscv_vsub_vx_i32m1(vclamped, delta, vl);
                    __riscv_vsse32_v_i32m1(samp_ptr, samp_byte_stride, vout, vl);

                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vs, delta, vl);
                    __riscv_vsse32_v_i32m1_m(m_le, active + j, act_byte_stride, vzero, vl);

                    j += (int)vl * i;
                }
            }
        } else {
            active[i] = 0;
        }
    }

    return total_reduction;
}
