/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5089
 * Dataset record id: teacher::codenet_c7bce3c17e5daf5c_variant_a::grounded_direct_v1
 * sample_id: codenet_c7bce3c17e5daf5c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
long long stride_threshold_adjust(int *data, int n, int start, int stride, int threshold, int bonus, int penalty) {
    long long acc = 0;
    int idx = start;
    if (data == 0 || n <= 0 || stride == 0) {
        return 0;
    }
    if (stride > 0 && idx < 0) {
        idx = 0;
    }
    if (stride < 0 && idx >= n) {
        idx = n - 1;
    }
    while (idx >= 0 && idx < n) {
        int v = *(data + idx);
        if (v < threshold) {
            v += bonus;
        } else {
            v -= penalty;
            if (v < 0) {
                v = 0;
            }
        }
        data[idx] = v;
        if ((idx & 1) == 0) {
            acc += (long long)v;
        } else {
            acc -= (long long)(v / 2);
        }
        idx += stride;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_threshold_adjust(int *data, int n, int start, int stride, int threshold, int bonus, int penalty)
{
    if (data == 0 || n <= 0 || stride == 0) {
        return 0;
    }

    int idx = start;
    if (stride > 0 && idx < 0) {
        idx = 0;
    }
    if (stride < 0 && idx >= n) {
        idx = n - 1;
    }
    if (idx < 0 || idx >= n) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int remaining;
    if (stride > 0) {
        remaining = ((n - 1 - idx) / stride) + 1;
    } else {
        remaining = (int)(((long long)idx / (-(long long)stride)) + 1LL);
    }
    if (remaining <= 0) {
        return 0;
    }

    const int stride_parity = stride & 1;

    int current_idx = idx;
    int *ptr = data + current_idx;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
    if (vlmax == 0) {
        return 0;
    }

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    while (remaining >= (int)vlmax) {
        size_t vl = vlmax;

        vint32m1_t v_src = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v_src, threshold, vl);

        vint32m1_t v_bonus = __riscv_vadd_vx_i32m1(v_src, bonus, vl);
        vint32m1_t v_sub = __riscv_vsub_vx_i32m1(v_src, penalty, vl);
        vint32m1_t v_clamp = __riscv_vmax_vx_i32m1(v_sub, 0, vl);

        vint32m1_t v = __riscv_vmerge_vvm_i32m1(v_clamp, v_bonus, m_lt, vl);
        __riscv_vsse32_v_i32m1(ptr, byte_stride, v, vl);

        vint32m1_t v_half = __riscv_vsra_vx_i32m1(v, 1, vl);
        vint32m1_t v_sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t v_odd = __riscv_vand_vx_i32m1(v, 1, vl);
        vint32m1_t v_corr = __riscv_vand_vv_i32m1(v_odd, v_sign, vl);
        v_half = __riscv_vadd_vv_i32m1(v_half, v_corr, vl);

        if (stride_parity == 0) {
            vint32m1_t v_contrib = ((current_idx & 1) == 0) ? v : __riscv_vneg_v_i32m1(v_half, vl);
            vint64m2_t v_w = __riscv_vwadd_vx_i64m2(v_contrib, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v_w, vl);
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vid_odd = __riscv_vand_vx_u32m1(vid, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vid_odd, (unsigned)(current_idx & 1), vl);

            vint32m1_t v_neg_half = __riscv_vneg_v_i32m1(v_half, vl);
            vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(v_neg_half, v, m_even, vl);
            vint64m2_t v_w = __riscv_vwadd_vx_i64m2(v_contrib, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v_w, vl);
        }

        ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
        current_idx += (int)((long long)vl * (long long)stride);
        remaining -= (int)vl;
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v0, vlmax);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

    while (remaining > 0) {
        int v = *ptr;
        if (v < threshold) {
            v += bonus;
        } else {
            v -= penalty;
            if (v < 0) {
                v = 0;
            }
        }
        *ptr = v;

        if ((current_idx & 1) == 0) {
            acc += (long long)v;
        } else {
            acc -= (long long)(v / 2);
        }

        ptr += stride;
        current_idx += stride;
        --remaining;
    }

    return acc;
}
