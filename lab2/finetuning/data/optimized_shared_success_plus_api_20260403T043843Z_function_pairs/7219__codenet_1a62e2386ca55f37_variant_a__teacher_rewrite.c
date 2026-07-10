/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7219
 * Dataset record id: teacher::codenet_1a62e2386ca55f37_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1a62e2386ca55f37_variant_a
 * split: val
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
int stride_gcd_shrink(int *data, int n, int stride, int cutoff) {
    if (data == 0 || n <= 0 || stride <= 0 || cutoff < 0) {
        return 0;
    }

    int idx = 0;
    int g = 0;
    while (idx < n) {
        int sample = data[idx];
        if (sample < 0) {
            sample = -sample;
        }

        if (sample != 0) {
            if (g == 0) {
                g = sample;
            } else {
                int left = g;
                int right = sample;
                while (right != 0) {
                    int next = left % right;
                    left = right;
                    right = next;
                }
                g = left;
            }
        }
        idx += stride;
    }

    if (g == 0) {
        return 0;
    }

    idx = 0;
    int reduced_sum = 0;
    while (idx < n) {
        int *p = data + idx;
        int scaled = *p / g;

        if (scaled > cutoff) {
            *p = scaled - cutoff;
        } else if (scaled < -cutoff) {
            *p = scaled + cutoff;
        } else {
            *p = 0;
        }

        if (*p < 0) {
            reduced_sum -= *p;
        } else {
            reduced_sum += *p;
        }

        idx += stride;
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_shrink(int *data, int n, int stride, int cutoff)
{
    if (data == 0 || n <= 0 || stride <= 0 || cutoff < 0) {
        return 0;
    }

    int idx = 0;
    int g = 0;
    int count = 0;
    while (idx < n) {
        int sample = data[idx];
        if (sample < 0) {
            sample = -sample;
        }

        if (sample != 0) {
            if (g == 0) {
                g = sample;
            } else {
                int left = g;
                int right = sample;
                while (right != 0) {
                    int next = left % right;
                    left = right;
                    right = next;
                }
                g = left;
            }
        }

        idx += stride;
        count += 1;
    }

    if (g == 0) {
        return 0;
    }

    int reduced_sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int i = 0;
    while (i + (int)vlmax <= count) {
        size_t vl = vlmax;
        int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vscaled = __riscv_vdiv_vx_i32m1(vx, g, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vscaled, cutoff, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vscaled, -cutoff, vl);

        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout_gt = __riscv_vsub_vx_i32m1(vscaled, cutoff, vl);
        vint32m1_t vout_lt = __riscv_vadd_vx_i32m1(vscaled, cutoff, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero_i, vout_gt, m_gt, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vout_lt, m_lt, vl);

        __riscv_vsse32_v_i32m1(base, byte_stride, vout, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vout, 0, vl);
        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vout);
        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t vneg_u = __riscv_vsub_vv_u32m1(vzero_u, vu, vl);
        vuint32m1_t vabs = __riscv_vmerge_vvm_u32m1(vu, vneg_u, m_neg, vl);

        vacc = __riscv_vadd_vv_u32m1(vacc, vabs, vl);
        i += (int)vl;
    }

    while (i < count) {
        int *p = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        int scaled = *p / g;

        if (scaled > cutoff) {
            *p = scaled - cutoff;
        } else if (scaled < -cutoff) {
            *p = scaled + cutoff;
        } else {
            *p = 0;
        }

        if (*p < 0) {
            reduced_sum -= *p;
        } else {
            reduced_sum += *p;
        }

        i += 1;
    }

    vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero_u, vlmax);
    unsigned int vec_sum = __riscv_vmv_x_s_u32m1_u32(vred);

    return reduced_sum + (int)vec_sum;
}
