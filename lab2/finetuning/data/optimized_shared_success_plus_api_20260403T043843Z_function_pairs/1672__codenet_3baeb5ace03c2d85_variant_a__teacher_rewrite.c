/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1672
 * Dataset record id: teacher::codenet_3baeb5ace03c2d85_variant_a::grounded_direct_v1
 * sample_id: codenet_3baeb5ace03c2d85_variant_a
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
int count_strided_target_windows(const int *arr, int length, int stride, int window, int target, int *best_diff) {
    if (arr == 0 || length <= 0 || stride <= 0 || window <= 0) {
        if (best_diff != 0) {
            *best_diff = -1;
        }
        return 0;
    }

    int count = 0;
    int global_best = -1;

    for (int offset = 0; offset < stride && offset < length; ++offset) {
        int sum = 0;
        int used = 0;

        for (int idx = offset; idx < length; idx += stride) {
            sum += arr[idx];
            used++;

            if (used > window) {
                sum -= arr[idx - window * stride];
                used--;
            }

            if (used == window) {
                int diff = sum - target;
                if (diff < 0) {
                    diff = -diff;
                }

                if (global_best < 0 || diff < global_best) {
                    global_best = diff;
                }

                if (sum == target) {
                    count++;
                }
            }
        }
    }

    if (best_diff != 0) {
        *best_diff = global_best;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_target_windows(const int *arr, int length, int stride, int window, int target, int *best_diff)
{
    if (arr == 0 || length <= 0 || stride <= 0 || window <= 0) {
        if (best_diff != 0) {
            *best_diff = -1;
        }
        return 0;
    }

    int offsets_total = stride < length ? stride : length;
    int max_chain_len = ((length - 1) / stride) + 1;
    if (window > max_chain_len) {
        if (best_diff != 0) {
            *best_diff = -1;
        }
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vcount_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vbest_acc = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

    for (int offset_base = 0; offset_base < offsets_total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(offsets_total - offset_base));

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);

        int chain_len = ((length - 1 - offset_base) / stride) + 1;
        for (int t = 0; t < chain_len; ++t) {
            int base_idx = offset_base + t * stride;
            uint32_t rem = (uint32_t)(length - base_idx);
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

            vint32m1_t vcur =
                __riscv_vle32_v_i32m1_m(active, (const int32_t *)(arr + base_idx), vl);
            vint32m1_t vsum_add = __riscv_vadd_vv_i32m1(vsum, vcur, vl);
            vsum = __riscv_vmerge_vvm_i32m1(vsum, vsum_add, active, vl);

            if (t >= window) {
                int drop_base = offset_base + (t - window) * stride;
                vint32m1_t vdrop =
                    __riscv_vle32_v_i32m1_m(active, (const int32_t *)(arr + drop_base), vl);
                vint32m1_t vsum_sub = __riscv_vsub_vv_i32m1(vsum, vdrop, vl);
                vsum = __riscv_vmerge_vvm_i32m1(vsum, vsum_sub, active, vl);
            }

            if (t + 1 >= window) {
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsum, target, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

                vabs = __riscv_vmerge_vvm_i32m1(vbest, vabs, active, vl);
                vbest = __riscv_vmin_vv_i32m1(vbest, vabs, vl);

                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                meq = __riscv_vmand_mm_b32(meq, active, vl);

                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);
            }
        }

        vcount_acc = __riscv_vadd_vv_i32m1(vcount_acc, vcount, vl);
        vbest_acc = __riscv_vmin_vv_i32m1(vbest_acc, vbest, vl);

        offset_base += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcount_red = __riscv_vredsum_vs_i32m1_i32m1(vcount_acc, vzero, vlmax);
    int count = __riscv_vmv_x_s_i32m1_i32(vcount_red);

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
    vint32m1_t vbest_red = __riscv_vredmin_vs_i32m1_i32m1(vbest_acc, vinit, vlmax);
    int global_best = __riscv_vmv_x_s_i32m1_i32(vbest_red);

    if (best_diff != 0) {
        *best_diff = global_best;
    }
    return count;
}
