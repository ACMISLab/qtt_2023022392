/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2280
 * Dataset record id: teacher::codenet_526c889f8e9a075e_variant_a::grounded_direct_v1
 * sample_id: codenet_526c889f8e9a075e_variant_a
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
int min_split_violations_stride(const int *arr, int n, int stride) {
    if (arr == 0 || n <= 0 || stride <= 0 || n > 20) {
        return -1;
    }

    int best = n;
    int total_trials = 1 << n;

    for (int trial = 0; trial < total_trials; ++trial) {
        int left_last = -2147483647 - 1;
        int right_last = -2147483647 - 1;
        int violations = 0;

        for (int i = 0; i < n; ++i) {
            int v = arr[i * stride];
            if ((trial >> i) & 1) {
                if (v >= left_last) {
                    left_last = v;
                } else {
                    ++violations;
                }
            } else {
                if (v >= right_last) {
                    right_last = v;
                } else {
                    ++violations;
                }
            }

            if (violations >= best) {
                break;
            }
        }

        if (violations < best) {
            best = violations;
            if (best == 0) {
                break;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_split_violations_stride(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0 || n > 20) {
        return -1;
    }

    int vals[20];
    for (int i = 0; i < n; ++i) {
        vals[i] = arr[(ptrdiff_t)i * (ptrdiff_t)stride];
    }

    uint32_t total_trials = 1u << (unsigned)n;
    uint32_t trial_base = 0;
    uint32_t best = (uint32_t)n;

    while (trial_base < total_trials && best != 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_trials - trial_base));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vtrial = __riscv_vadd_vx_u32m1(vid, trial_base, vl);

        vint32m1_t vleft = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
        vint32m1_t vright = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
        vuint32m1_t vviol = __riscv_vmv_v_x_u32m1(0, vl);

        for (int i = 0; i < n; ++i) {
            vuint32m1_t vshift = __riscv_vsrl_vx_u32m1(vtrial, (unsigned)i, vl);
            vuint32m1_t vbit = __riscv_vand_vx_u32m1(vshift, 1u, vl);

            vbool32_t left_sel = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vbool32_t right_sel = __riscv_vmseq_vx_u32m1_b32(vbit, 0u, vl);

            int v = vals[i];

            vint32m1_t vlast = __riscv_vmerge_vvm_i32m1(vright, vleft, left_sel, vl);
            vbool32_t viol = __riscv_vmsgt_vx_i32m1_b32(vlast, v, vl);

            vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1u, viol, vl);
            vviol = __riscv_vadd_vv_u32m1(vviol, inc, vl);

            vbool32_t upd = __riscv_vmsle_vx_i32m1_b32(vlast, v, vl);
            vint32m1_t new_last = __riscv_vmerge_vxm_i32m1(vlast, v, upd, vl);

            vleft = __riscv_vmerge_vvm_i32m1(vleft, new_last, left_sel, vl);
            vright = __riscv_vmerge_vvm_i32m1(vright, new_last, right_sel, vl);
        }

        vuint32m1_t vmax = __riscv_vmv_v_x_u32m1((uint32_t)-1, 1);
        vuint32m1_t vmin = __riscv_vredminu_vs_u32m1_u32m1(vviol, vmax, vl);
        uint32_t chunk_min = (uint32_t)__riscv_vmv_x_s_u32m1_u32(vmin);
        if (chunk_min < best) {
            best = chunk_min;
        }

        trial_base += (uint32_t)vl;
    }

    return (int)best;
}
