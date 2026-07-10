/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1647
 * Dataset record id: teacher::codenet_3ab46c881857046b_variant_a::grounded_direct_v1
 * sample_id: codenet_3ab46c881857046b_variant_a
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
long long accumulate_strided_balance(const int *height, int length, int stride, int *suffix_peak) {
    if (height == 0 || suffix_peak == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = length - 1; i >= 0; --i) {
        int curr = *(height + i);
        int next = i + stride;
        if (next < length && suffix_peak[next] > curr) {
            curr = suffix_peak[next];
        }
        suffix_peak[i] = curr;
    }

    int left_peak = *height;
    long long score = 0;

    for (int i = stride; i < length; i += stride) {
        int left_neighbor = *(height + (i - stride));
        if (left_neighbor > left_peak) {
            left_peak = left_neighbor;
        }

        int cap = left_peak;
        if (suffix_peak[i] < cap) {
            cap = suffix_peak[i];
        }

        int current = *(height + i);
        if (current < cap) {
            score += (long long)(cap - current);
        } else if (current > cap + stride) {
            score -= (long long)((current - cap) / 2);
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_strided_balance(const int *height, int length, int stride, int *suffix_peak)
{
    if (height == 0 || suffix_peak == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = length - 1; i >= 0; --i) {
        int curr = *(height + i);
        int next = i + stride;
        if (next < length && suffix_peak[next] > curr) {
            curr = suffix_peak[next];
        }
        suffix_peak[i] = curr;
    }

    int left_peak = *height;

    const int npos = (length - 1) / stride + 1;
    const int total = npos - 1;
    if (total <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));

        int left_arr[(int)vl];
        for (size_t t = 0; t < vl; ++t) {
            int kpos = idx + (int)t + 1;
            int left_neighbor = *(height + (kpos - 1) * stride);
            if (left_neighbor > left_peak) {
                left_peak = left_neighbor;
            }
            left_arr[t] = left_peak;
        }

        const int32_t *curr_base = (const int32_t *)(height + (idx + 1) * stride);
        const int32_t *right_base = (const int32_t *)(suffix_peak + (idx + 1) * stride);

        vint32m1_t currv = __riscv_vlse32_v_i32m1(curr_base, byte_stride, vl);
        vint32m1_t rightv = __riscv_vlse32_v_i32m1(right_base, byte_stride, vl);
        vint32m1_t leftv = __riscv_vle32_v_i32m1((const int32_t *)left_arr, vl);

        vint32m1_t capv = __riscv_vmin_vv_i32m1(leftv, rightv, vl);

        vint32m1_t deltav = __riscv_vsub_vv_i32m1(capv, currv, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(deltav, 0, vl);
        vint32m1_t addv = __riscv_vmerge_vxm_i32m1(deltav, 0, m_pos, vl);

        vint32m1_t cap_plus = __riscv_vadd_vx_i32m1(capv, stride, vl);
        vbool32_t m_pen = __riscv_vmsgt_vv_i32m1_b32(currv, cap_plus, vl);
        vint32m1_t diff2v = __riscv_vsub_vv_i32m1(currv, capv, vl);
        vint32m1_t halfv = __riscv_vsra_vx_i32m1(diff2v, 1, vl);
        vint32m1_t penv = __riscv_vmerge_vxm_i32m1(halfv, 0, m_pen, vl);

        vint32m1_t contribv = __riscv_vsub_vv_i32m1(addv, penv, vl);
        vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contribv, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vl);

        idx += (int)vl;
    }

    vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
    long score = 0;
    __riscv_vse64_v_i64m1(&score, red, __riscv_vsetvl_e64m1(1));
    return (long long)score;
}
