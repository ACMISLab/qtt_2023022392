/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2088
 * Dataset record id: teacher::codenet_4b4682b740e89b52_variant_a::grounded_direct_v1
 * sample_id: codenet_4b4682b740e89b52_variant_a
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
int longest_mirror_run_stride(const int *a, int n, int stride, int tolerance, int *best_center) {
    if (best_center) {
        *best_center = -1;
    }
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    int center = 0;
    int max_len = 0;
    long max_sum = 0;

    while (center < n) {
        int len = 1;
        long sum = a[center];
        int delta = stride;

        while (center - delta >= 0 && center + delta < n) {
            int left = *(a + center - delta);
            int right = *(a + center + delta);
            long diff = (long)left - (long)right;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > (long)tolerance) {
                break;
            }

            sum += (long)left + (long)right;
            len += 2;
            delta += stride;
        }

        if (len > max_len || (len == max_len && sum > max_sum)) {
            max_len = len;
            max_sum = sum;
            if (best_center) {
                *best_center = center;
            }
        }

        center += 1;
    }

    return max_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_mirror_run_stride(const int *a, int n, int stride, int tolerance, int *best_center)
{
    if (best_center) {
        *best_center = -1;
    }
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    int max_len = 0;
    long max_sum = 0;
    const long tol = (long)tolerance;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int center = 0; center < n; center += 1) {
        int left_steps = center / stride;
        int right_steps = (n - 1 - center) / stride;
        int pair_count = left_steps < right_steps ? left_steps : right_steps;

        size_t pairs_done = 0;
        vint64m2_t vsum_acc = vzero64;

        while (pairs_done < (size_t)pair_count) {
            size_t remain = (size_t)pair_count - pairs_done;
            size_t chunk = remain < vlmax ? remain : vlmax;

            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

            ptrdiff_t delta = (ptrdiff_t)(pairs_done + 1) * (ptrdiff_t)stride;
            const int32_t *left_base = (const int32_t *)(a + (ptrdiff_t)center - delta);
            const int32_t *right_base = (const int32_t *)(a + (ptrdiff_t)center + delta);

            vint32m1_t vleft = __riscv_vlse32_v_i32m1_m(m_active, left_base, -byte_stride, vlmax);
            vint32m1_t vright = __riscv_vlse32_v_i32m1_m(m_active, right_base, byte_stride, vlmax);

            vint64m2_t vdiff = __riscv_vwsub_vv_i64m2(vleft, vright, vlmax);
            vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(vdiff, 0, vlmax);
            vint64m2_t vdiff_neg = __riscv_vneg_v_i64m2(vdiff, vlmax);
            vint64m2_t vdiff_abs = __riscv_vmerge_vvm_i64m2(vdiff, vdiff_neg, m_neg, vlmax);
            vbool32_t m_fail = __riscv_vmsgt_vx_i64m2_b32(vdiff_abs, tol, vlmax);

            long first_fail = __riscv_vfirst_m_b32(m_fail, vlmax);
            vint64m2_t vpair_sum = __riscv_vwadd_vv_i64m2(vleft, vright, vlmax);

            if (first_fail < 0) {
                vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vpair_sum, vlmax);
                pairs_done += chunk;
                continue;
            }

            size_t good = (size_t)first_fail;
            if (good != 0) {
                vbool32_t m_good = __riscv_vmsltu_vx_u32m1_b32(vid, good, vlmax);
                vsum_acc = __riscv_vadd_vv_i64m2_m(m_good, vsum_acc, vpair_sum, vlmax);
            }
            pairs_done += good;
            break;
        }

        int len = 1 + 2 * (int)pairs_done;
        long sum = (long)a[center];
        {
            vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vinit, vlmax);
            int64_t tmp[1];
            __riscv_vse64_v_i64m1(tmp, vred, 1);
            sum += (long)tmp[0];
        }

        if (len > max_len || (len == max_len && sum > max_sum)) {
            max_len = len;
            max_sum = sum;
            if (best_center) {
                *best_center = center;
            }
        }
    }

    return max_len;
}
