/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4204
 * Dataset record id: teacher::codenet_a1649fe83c2b4e95_variant_a::grounded_direct_v1
 * sample_id: codenet_a1649fe83c2b4e95_variant_a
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
int stabilize_strided_signal(int *arr, int n, int stride, int max_step)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_step < 0) {
        max_step = 0;
    }

    int penalty = 0;

    for (int lane = 0; lane < stride; ++lane) {
        if (lane >= n) {
            break;
        }

        int prev = arr[lane];
        for (int i = lane + stride; i < n; i += stride) {
            int *cell = arr + i;
            int cur = *cell;

            if (cur < prev) {
                penalty += prev - cur;
                cur = prev;
                *cell = cur;
            } else if (cur - prev > max_step) {
                penalty += (cur - prev) - max_step;
                cur = prev + max_step;
                *cell = cur;
            }

            prev = cur;
        }
    }

    int variation = 0;
    for (int i = 1; i < n; ++i) {
        int diff = arr[i] - arr[i - 1];
        variation += (diff >= 0) ? diff : -diff;
    }

    return variation - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_strided_signal(int *arr, int n, int stride, int max_step)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_step < 0) {
        max_step = 0;
    }

    int lanes_total = (stride < n) ? stride : n;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)lanes_total);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vpen_acc = vzero;

    for (int lane_start = 0; lane_start < lanes_total;) {
        size_t vl_block = __riscv_vsetvl_e32m1((size_t)(lanes_total - lane_start));
        vint32m1_t vprev = __riscv_vle32_v_i32m1(arr + lane_start, vl_block);

        for (int pos = lane_start + stride; pos < n; pos += stride) {
            size_t avail = (size_t)(n - pos);
            size_t vl = __riscv_vsetvl_e32m1(avail < vl_block ? avail : vl_block);

            vint32m1_t vcur = __riscv_vle32_v_i32m1(arr + pos, vl);
            vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vdiff, max_step, vl);

            vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vpen_lt = __riscv_vsub_vv_i32m1(vprev, vcur, vl);
            vint32m1_t vpen_gt = __riscv_vsub_vx_i32m1(vdiff, max_step, vl);
            vpen_acc = __riscv_vadd_vv_i32m1(vpen_acc, __riscv_vmerge_vvm_i32m1(vzeros, vpen_lt, mlt, vl), vl);
            vpen_acc = __riscv_vadd_vv_i32m1(vpen_acc, __riscv_vmerge_vvm_i32m1(vzeros, vpen_gt, mgt, vl), vl);

            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vcur, vprev, mlt, vl);
            vint32m1_t vcap = __riscv_vadd_vx_i32m1(vprev, max_step, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vcap, mgt, vl);

            __riscv_vse32_v_i32m1(arr + pos, vout, vl);
            vprev = vout;

            if (avail < vl_block) {
                break;
            }
        }

        lane_start += (int)vl_block;
    }

    int penalty = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vpen_acc, vzero, vlmax));

    if (n == 1) {
        return -penalty;
    }

    size_t vlmax_var = __riscv_vsetvl_e32m1((size_t)(n - 1));
    vint32m1_t vvar_acc = __riscv_vmv_v_x_i32m1(0, vlmax_var);
    for (int i = 1; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vcur = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t vpre = __riscv_vle32_v_i32m1(arr + i - 1, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vpre, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg, vl);
        vvar_acc = __riscv_vadd_vv_i32m1(vvar_acc, vabs, vl);
        i += (int)vl;
    }

    int variation = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(vvar_acc, __riscv_vmv_v_x_i32m1(0, vlmax_var), vlmax_var));
    return variation - penalty;
}
