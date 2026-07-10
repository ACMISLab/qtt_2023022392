/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3321
 * Dataset record id: teacher::codenet_7e0987156fc5b39d_variant_a::grounded_direct_v1
 * sample_id: codenet_7e0987156fc5b39d_variant_a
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
int split_stride_blocks_min_diff(const int *data, int n, int stride, int block_len,
                                 long long *left_sum_out, long long *right_sum_out) {
    if (!data || !left_sum_out || !right_sum_out || n <= 0 || stride <= 0 || block_len <= 0) {
        return 0;
    }

    int blocks = 0;
    int step = stride * block_len;
    if (step <= 0) {
        return 0;
    }

    for (int base = 0; base < n; base += step) {
        int m = 0;
        for (int j = 0; j < block_len && m < 20; ++j) {
            int idx = base + j * stride;
            if (idx >= n) {
                break;
            }
            ++m;
        }
        if (m == 0) {
            continue;
        }

        unsigned int mask_limit = 1u << m;
        long long best_left = 0;
        long long best_right = 0;
        long long best_diff = -1;

        for (unsigned int mask = 0; mask < mask_limit; ++mask) {
            long long left = 0;
            long long right = 0;

            for (int j = 0; j < m; ++j) {
                int idx = base + j * stride;
                int v = data[idx];
                if (mask & (1u << j)) {
                    left += v;
                } else {
                    right += v;
                }
            }

            long long diff = left - right;
            if (diff < 0) {
                diff = -diff;
            }

            if (best_diff < 0 || diff < best_diff || (diff == best_diff && left > best_left)) {
                best_diff = diff;
                best_left = left;
                best_right = right;
            }
        }

        if (best_left < best_right) {
            long long tmp = best_left;
            best_left = best_right;
            best_right = tmp;
        }

        left_sum_out[blocks] = best_left;
        right_sum_out[blocks] = best_right;
        ++blocks;
    }

    return blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_stride_blocks_min_diff(const int *data, int n, int stride, int block_len, long long *left_sum_out, long long *right_sum_out)
{
    if (!data || !left_sum_out || !right_sum_out || n <= 0 || stride <= 0 || block_len <= 0) {
        return 0;
    }

    int blocks = 0;
    int step = stride * block_len;
    if (step <= 0) {
        return 0;
    }

    for (int base = 0; base < n; base += step) {
        int m = 0;
        for (int j = 0; j < block_len && m < 20; ++j) {
            int idx = base + j * stride;
            if (idx >= n) {
                break;
            }
            ++m;
        }
        if (m == 0) {
            continue;
        }

        int64_t vals64[20];
        int64_t total_sum = 0;
        for (int j = 0; j < m; ++j) {
            int idx = base + j * stride;
            int64_t v = (int64_t)data[idx];
            vals64[j] = v;
            total_sum += v;
        }

        unsigned int mask_limit = 1u << m;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)mask_limit);
        const int64_t diff_init = (int64_t)0x7fffffffffffffffLL;
        vint64m2_t vbest_diff = __riscv_vmv_v_x_i64m2(diff_init, vlmax);
        vint64m2_t vbest_left = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (unsigned int mask_base = 0; mask_base < mask_limit; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(mask_limit - mask_base));
            vuint32m1_t vmask = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), mask_base, vl);

            vint64m2_t vleft = __riscv_vmv_v_x_i64m2(0, vl);
            for (int j = 0; j < m; ++j) {
                vuint32m1_t t = __riscv_vsrl_vx_u32m1(vmask, (unsigned int)j, vl);
                t = __riscv_vand_vx_u32m1(t, 1u, vl);
                vbool32_t mbit = __riscv_vmseq_vx_u32m1_b32(t, 1u, vl);
                vleft = __riscv_vadd_vx_i64m2_m(mbit, vleft, vals64[j], vl);
            }

            vint64m2_t vtwol = __riscv_vadd_vv_i64m2(vleft, vleft, vl);
            vint64m2_t vtmp = __riscv_vsub_vx_i64m2(vtwol, total_sum, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vtmp, 0, vl);
            vint64m2_t vdiff = __riscv_vmerge_vvm_i64m2(vtmp, __riscv_vneg_v_i64m2(vtmp, vl), mneg, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i64m2_b32(vdiff, vbest_diff, vl);
            vbool32_t m_eq = __riscv_vmseq_vv_i64m2_b32(vdiff, vbest_diff, vl);
            vbool32_t m_left_gt = __riscv_vmsgt_vv_i64m2_b32(vleft, vbest_left, vl);
            vbool32_t m_tie = __riscv_vmand_mm_b32(m_eq, m_left_gt, vl);
            vbool32_t m_better = __riscv_vmor_mm_b32(m_lt, m_tie, vl);

            vbest_diff = __riscv_vmerge_vvm_i64m2(vbest_diff, vdiff, m_better, vl);
            vbest_left = __riscv_vmerge_vvm_i64m2(vbest_left, vleft, m_better, vl);

            mask_base += (unsigned int)vl;
        }

        int64_t diff_lanes[vlmax];
        int64_t left_lanes[vlmax];
        __riscv_vse64_v_i64m2(diff_lanes, vbest_diff, vlmax);
        __riscv_vse64_v_i64m2(left_lanes, vbest_left, vlmax);

        int64_t best_diff = diff_lanes[0];
        int64_t best_left = left_lanes[0];
        for (size_t i = 1; i < vlmax; ++i) {
            int64_t d = diff_lanes[i];
            int64_t l = left_lanes[i];
            if (d < best_diff || (d == best_diff && l > best_left)) {
                best_diff = d;
                best_left = l;
            }
        }

        (void)best_diff;
        long long best_right = (long long)(total_sum - best_left);
        long long best_left_ll = (long long)best_left;
        if (best_left_ll < best_right) {
            long long tmp = best_left_ll;
            best_left_ll = best_right;
            best_right = tmp;
        }

        left_sum_out[blocks] = best_left_ll;
        right_sum_out[blocks] = best_right;
        ++blocks;
    }

    return blocks;
}
