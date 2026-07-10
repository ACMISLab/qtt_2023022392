/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0328
 * Dataset record id: teacher::codenet_0289d07bcc629c9b_variant_a::grounded_direct_v1
 * sample_id: codenet_0289d07bcc629c9b_variant_a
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
int stride_pair_score(const int *a, const int *b, int n, int stride, int tolerance) {
    int score = 0;
    int streak = 0;

    if (stride <= 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int diff = a[i] - b[i];
        if (diff < 0) {
            diff = -diff;
        }

        if (diff <= tolerance) {
            score += a[i] + b[i];
            streak++;
            if ((streak & 1) == 0) {
                score += diff;
            }
        } else {
            score -= diff;
            streak = 0;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_pair_score(const int *a, const int *b, int n, int stride, int tolerance)
{
    int score = 0;
    int parity = 0;

    if (stride <= 0 || n <= 0) {
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count;) {
        size_t blk = (size_t)(count - i);
        if (blk > 64) {
            blk = 64;
        }
        size_t vl = __riscv_vsetvl_e32m1(blk);

        const int32_t *base_a = (const int32_t *)a + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int32_t *base_b = (const int32_t *)b + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t va = __riscv_vlse32_v_i32m1(base_a, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(base_b, byte_stride, vl);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(va, vb, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
        vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

        vbool32_t m_good = __riscv_vmsle_vx_i32m1_b32(vdiff, tolerance, vl);

        uint8_t good_bytes[8] = {0};
        __riscv_vsm_v_b32(good_bytes, m_good, vl);
        uint64_t good_bits = 0;
        memcpy(&good_bits, good_bytes, (vl + 7) / 8);

        uint64_t add_bits = 0;
        for (size_t lane = 0; lane < vl; ++lane) {
            if ((good_bits >> lane) & 1ULL) {
                if (parity) {
                    add_bits |= (1ULL << lane);
                }
                parity ^= 1;
            } else {
                parity = 0;
            }
        }

        uint8_t add_bytes[8] = {0};
        memcpy(add_bytes, &add_bits, (vl + 7) / 8);
        vbool32_t m_add = __riscv_vlm_v_b32(add_bytes, vl);

        vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
        (void)v_one;

        vint32m1_t good_sums = __riscv_vmerge_vvm_i32m1(vzero, vsum, m_good, vl);
        vint32m1_t good_diffs = __riscv_vmerge_vvm_i32m1(vzero, vdiff, m_good, vl);
        vint32m1_t add_diffs = __riscv_vmerge_vvm_i32m1(vzero, vdiff, m_add, vl);

        vint32m1_t red_all = __riscv_vredsum_vs_i32m1_i32m1(vdiff, vzero, vl);
        vint32m1_t red_good_sum = __riscv_vredsum_vs_i32m1_i32m1(good_sums, vzero, vl);
        vint32m1_t red_good_diff = __riscv_vredsum_vs_i32m1_i32m1(good_diffs, vzero, vl);
        vint32m1_t red_add_diff = __riscv_vredsum_vs_i32m1_i32m1(add_diffs, vzero, vl);

        int sum_all = 0, sum_gs = 0, sum_gd = 0, sum_ad = 0;
        __riscv_vse32_v_i32m1(&sum_all, red_all, 1);
        __riscv_vse32_v_i32m1(&sum_gs, red_good_sum, 1);
        __riscv_vse32_v_i32m1(&sum_gd, red_good_diff, 1);
        __riscv_vse32_v_i32m1(&sum_ad, red_add_diff, 1);

        score += sum_gs - sum_all + sum_gd + sum_ad;
        i += (int)vl;
    }

    return score;
}
