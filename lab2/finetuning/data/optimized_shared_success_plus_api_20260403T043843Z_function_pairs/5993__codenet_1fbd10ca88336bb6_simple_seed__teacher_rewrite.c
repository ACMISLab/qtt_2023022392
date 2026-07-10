/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5993
 * Dataset record id: teacher::codenet_1fbd10ca88336bb6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_1fbd10ca88336bb6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
void solve_simple(int H, int W, const int *pairs, int count, int *ans) {
    int target = H * H + W * W;
    int best = 2147483647;
    int outH = 0;
    int outW = 0;
    int found = 0;
    for (int i = 0; i < count; ++i) {
        int h = pairs[2 * i];
        int w = pairs[2 * i + 1];
        int sum = h * h + w * w;
        if (!found && sum == target && h > H) {
            outH = h;
            outW = w;
            found = 1;
        } else if (!found && sum > target && sum < best) {
            best = sum;
            outH = h;
            outW = w;
        }
    }
    ans[0] = outH;
    ans[1] = outW;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve_simple(int H, int W, const int *pairs, int count, int *ans)
{
    int target = H * H + W * W;
    int best = INT_MAX;
    int outH = 0;
    int outW = 0;
    int found = 0;

    const int32_t *p = (const int32_t *)pairs;
    const ptrdiff_t stride = (ptrdiff_t)(2 * (int)sizeof(int32_t));

    int i = 0;
    while (i < count && !found) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int32_t *base = p + (ptrdiff_t)(2 * i);
        vint32m1_t vh = __riscv_vlse32_v_i32m1(base, stride, vl);
        vint32m1_t vw = __riscv_vlse32_v_i32m1(base + 1, stride, vl);

        vint32m1_t vhh = __riscv_vmul_vv_i32m1(vh, vh, vl);
        vint32m1_t vww = __riscv_vmul_vv_i32m1(vw, vw, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vhh, vww, vl);

        vbool32_t m_sum_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
        vbool32_t m_h_gt = __riscv_vmsgt_vx_i32m1_b32(vh, H, vl);
        vbool32_t m_found = __riscv_vmand_mm_b32(m_sum_eq, m_h_gt, vl);

        long fidx = __riscv_vfirst_m_b32(m_found, vl);
        if (fidx >= 0) {
            size_t off = (size_t)fidx;
            vint32m1_t vh_sel = __riscv_vslidedown_vx_i32m1(vh, off, vl);
            vint32m1_t vw_sel = __riscv_vslidedown_vx_i32m1(vw, off, vl);
            outH = (int)__riscv_vmv_x_s_i32m1_i32(vh_sel);
            outW = (int)__riscv_vmv_x_s_i32m1_i32(vw_sel);
            found = 1;
            break;
        }

        vbool32_t m_gt_target = __riscv_vmsgt_vx_i32m1_b32(vsum, target, vl);
        if (best != INT_MAX) {
            vbool32_t m_lt_best = __riscv_vmslt_vx_i32m1_b32(vsum, best, vl);
            m_gt_target = __riscv_vmand_mm_b32(m_gt_target, m_lt_best, vl);
        }

        if (__riscv_vfirst_m_b32(m_gt_target, vl) >= 0) {
            vint32m1_t vmasked = __riscv_vmerge_vxm_i32m1(vsum, INT32_MAX, m_gt_target, vl);
            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INT32_MAX, vl);
            vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmasked, vinit, vl);
            int32_t min_val = __riscv_vmv_x_s_i32m1_i32(vred);

            if ((int)min_val < best) {
                best = (int)min_val;
                vbool32_t m_min = __riscv_vmseq_vx_i32m1_b32(vsum, min_val, vl);
                m_min = __riscv_vmand_mm_b32(m_min, m_gt_target, vl);
                long midx = __riscv_vfirst_m_b32(m_min, vl);
                if (midx >= 0) {
                    size_t off = (size_t)midx;
                    vint32m1_t vh_sel = __riscv_vslidedown_vx_i32m1(vh, off, vl);
                    vint32m1_t vw_sel = __riscv_vslidedown_vx_i32m1(vw, off, vl);
                    outH = (int)__riscv_vmv_x_s_i32m1_i32(vh_sel);
                    outW = (int)__riscv_vmv_x_s_i32m1_i32(vw_sel);
                }
            }
        }

        i += (int)vl;
    }

    ans[0] = outH;
    ans[1] = outW;
}
