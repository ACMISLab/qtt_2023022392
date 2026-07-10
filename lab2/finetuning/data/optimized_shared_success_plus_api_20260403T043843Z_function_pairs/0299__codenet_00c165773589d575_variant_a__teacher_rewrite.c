/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0299
 * Dataset record id: teacher::codenet_00c165773589d575_variant_a::grounded_direct_v1
 * sample_id: codenet_00c165773589d575_variant_a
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
int search_balanced_monotone_split(const int *a, int n, int window, int stride, int *best_gap) {
    int start, mask;
    int found = 0;
    int global_best = 0x7fffffff;

    if (a == 0 || best_gap == 0 || n <= 0 || window <= 1 || window > 16 || stride <= 0) {
        return 0;
    }
    if ((window - 1) * stride >= n) {
        return 0;
    }

    for (start = 0; start + (window - 1) * stride < n; ++start) {
        for (mask = 0; mask < (1 << window); ++mask) {
            int left[16];
            int right[16];
            int lc = 0;
            int rc = 0;
            int i;
            int ok = 1;
            int sum_left = 0;
            int sum_right = 0;

            for (i = 0; i < window; ++i) {
                int v = *(a + start + i * stride);
                if ((mask >> i) & 1) {
                    left[lc++] = v;
                } else {
                    right[rc++] = v;
                }
            }

            for (i = 1; i < lc; ++i) {
                if (left[i] < left[i - 1]) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            for (i = 1; i < rc; ++i) {
                if (right[i] < right[i - 1]) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            for (i = 0; i < lc; ++i) {
                sum_left += left[i];
            }
            for (i = 0; i < rc; ++i) {
                sum_right += right[i];
            }

            {
                int gap = sum_left - sum_right;
                if (gap < 0) {
                    gap = -gap;
                }
                if (gap < global_best) {
                    global_best = gap;
                    found = 1;
                }
            }
        }
    }

    if (found) {
        *best_gap = global_best;
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search_balanced_monotone_split(const int *a, int n, int window, int stride, int *best_gap)
{
    int start;
    int found = 0;
    int global_best = 0x7fffffff;
    ptrdiff_t byte_stride;

    if (a == 0 || best_gap == 0 || n <= 0 || window <= 1 || window > 16 || stride <= 0) {
        return 0;
    }
    if ((window - 1) * stride >= n) {
        return 0;
    }

    byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (start = 0; start + (window - 1) * stride < n; ++start) {
        int gathered[16];
        int gi = 0;

        while (gi < window) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window - gi));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(a + start + gi * stride, byte_stride, vl);
            __riscv_vse32_v_i32m1(gathered + gi, vs, vl);
            gi += (int)vl;
        }

        const int mask_limit = (1 << window);
        for (int mask_base = 0; mask_base < mask_limit; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(mask_limit - mask_base));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vmask = __riscv_vadd_vx_u32m1(vid, (uint32_t)mask_base, vl);

            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vl);
            vbool32_t ok = __riscv_vmsne_vx_u32m1_b32(vone, 0u, vl);

            vint32m1_t last_left = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
            vint32m1_t last_right = last_left;
            vint32m1_t sum_left = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t sum_right = __riscv_vmv_v_x_i32m1(0, vl);

            for (int i = 0; i < window; ++i) {
                vuint32m1_t vbit = __riscv_vsrl_vx_u32m1(vmask, (uint32_t)i, vl);
                vbit = __riscv_vand_vx_u32m1(vbit, 1u, vl);
                vbool32_t m_left = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
                vbool32_t m_right = __riscv_vmnot_m_b32(m_left, vl);

                vint32m1_t vval = __riscv_vmv_v_x_i32m1(gathered[i], vl);

                vbool32_t cmp_left = __riscv_vmslt_vv_i32m1_b32(vval, last_left, vl);
                vbool32_t cmp_right = __riscv_vmslt_vv_i32m1_b32(vval, last_right, vl);
                vbool32_t viol = __riscv_vmor_mm_b32(__riscv_vmand_mm_b32(m_left, cmp_left, vl),
                                                     __riscv_vmand_mm_b32(m_right, cmp_right, vl), vl);
                viol = __riscv_vmand_mm_b32(viol, ok, vl);
                ok = __riscv_vmand_mm_b32(ok, __riscv_vmnot_m_b32(viol, vl), vl);

                vbool32_t upd_left = __riscv_vmand_mm_b32(ok, m_left, vl);
                vbool32_t upd_right = __riscv_vmand_mm_b32(ok, m_right, vl);

                last_left = __riscv_vmerge_vvm_i32m1(last_left, vval, upd_left, vl);
                last_right = __riscv_vmerge_vvm_i32m1(last_right, vval, upd_right, vl);
                vint32m1_t sum_left_new = __riscv_vadd_vv_i32m1(sum_left, vval, vl);
                sum_left = __riscv_vmerge_vvm_i32m1(sum_left, sum_left_new, upd_left, vl);
                vint32m1_t sum_right_new = __riscv_vadd_vv_i32m1(sum_right, vval, vl);
                sum_right = __riscv_vmerge_vvm_i32m1(sum_right, sum_right_new, upd_right, vl);
            }

            vint32m1_t diff = __riscv_vsub_vv_i32m1(sum_left, sum_right, vl);
            vbool32_t diff_neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
            vint32m1_t neg_diff = __riscv_vneg_v_i32m1(diff, vl);
            vint32m1_t gap = __riscv_vmerge_vvm_i32m1(diff, neg_diff, diff_neg, vl);
            vbool32_t not_ok = __riscv_vmnot_m_b32(ok, vl);
            gap = __riscv_vmerge_vxm_i32m1(gap, 0x7fffffff, not_ok, vl);

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x7fffffff, 1);
            vint32m1_t vmin = __riscv_vredmin_vs_i32m1_i32m1(gap, vinit, vl);
            int chunk_min = __riscv_vmv_x_s_i32m1_i32(vmin);
            if (chunk_min < global_best) {
                global_best = chunk_min;
                found = 1;
            }

            mask_base += (int)vl;
        }
    }

    if (found) {
        *best_gap = global_best;
    }
    return found;
}
