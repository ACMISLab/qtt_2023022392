/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5523
 * Dataset record id: teacher::codenet_db89602035ab13bb_variant_a::grounded_direct_v1
 * sample_id: codenet_db89602035ab13bb_variant_a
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
long long sieve_style_stride_reduce(const int *values, int n, int stride, unsigned char *active, int *score) {
    if (!values || !active || !score || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
        score[i] = 0;
    }
    active[0] = 0;
    if (n > 1) {
        active[1] = 0;
    }

    long long total = 0;

    for (int i = 2; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int anchor = values[i];
        int next = values[(i + stride) % n];
        int self_delta = next - anchor;
        if (self_delta >= 0) {
            score[i] += self_delta;
            total += self_delta;
        } else {
            score[i] += -self_delta;
            total += anchor;
        }

        for (int k = i + i; k < n; k += i) {
            active[k] = 0;
            int diff = values[k] - anchor;
            if (diff > 0) {
                score[k] += diff;
            } else if (((k / i) & 1) != 0) {
                score[k] += -diff;
            } else {
                score[k] += (-diff) / 2;
            }
        }
    }

    for (int p = stride - 1; p < n; p += stride) {
        total += active[p] ? score[p] : -(score[p] / 3);
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sieve_style_stride_reduce(const int *values, int n, int stride, unsigned char *active, int *score)
{
    if (!values || !active || !score || n <= 0 || stride <= 0) {
        return 0;
    }

    long long total = 0;
    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vuint8m1_t vone8 = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(active + idx, vone8, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(score + idx, vzero32, vl);
        idx += (int)vl;
    }
    active[0] = 0;
    if (n > 1) {
        active[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int anchor = values[i];
        int next = values[(i + stride) % n];
        int self_delta = next - anchor;
        if (self_delta >= 0) {
            score[i] += self_delta;
            total += (long long)self_delta;
        } else {
            score[i] += -self_delta;
            total += (long long)anchor;
        }

        ptrdiff_t stride32 = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        ptrdiff_t stride8 = (ptrdiff_t)i;
        int k = i + i;
        int q = 2;
        while (k < n) {
            int remaining = 1 + (n - 1 - k) / i;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v_values = __riscv_vlse32_v_i32m1(values + k, stride32, vl);
            vint32m1_t v_score = __riscv_vlse32_v_i32m1(score + k, stride32, vl);
            vint32m1_t v_diff = __riscv_vsub_vx_i32m1(v_values, anchor, vl);

            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_diff, 0, vl);

            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_abs = __riscv_vsub_vv_i32m1(v_zero, v_diff, vl);
            vint32m1_t v_half = __riscv_vsra_vx_i32m1(v_abs, 1, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vq = __riscv_vadd_vx_u32m1(vid, (unsigned)q, vl);
            vuint32m1_t vq_lsb = __riscv_vand_vx_u32m1(vq, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vq_lsb, 0, vl);

            vint32m1_t v_neg = __riscv_vmerge_vvm_i32m1(v_half, v_abs, m_odd, vl);
            vint32m1_t v_add = __riscv_vmerge_vvm_i32m1(v_neg, v_diff, m_pos, vl);

            vint32m1_t v_new = __riscv_vadd_vv_i32m1(v_score, v_add, vl);
            __riscv_vsse32_v_i32m1(score + k, stride32, v_new, vl);

            vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1(active + k, stride8, vzero8, vl);

            k += (int)vl * i;
            q += (int)vl;
        }
    }

    for (int p = stride - 1; p < n; p += stride) {
        total += active[p] ? (long long)score[p] : (long long)(-(score[p] / 3));
    }

    return total;
}
