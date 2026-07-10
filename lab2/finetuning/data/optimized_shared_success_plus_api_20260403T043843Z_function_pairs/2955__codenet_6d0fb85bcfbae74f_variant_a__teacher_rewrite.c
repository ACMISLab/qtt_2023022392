/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2955
 * Dataset record id: teacher::codenet_6d0fb85bcfbae74f_variant_a::grounded_direct_v1
 * sample_id: codenet_6d0fb85bcfbae74f_variant_a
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
int stride_conditional_accumulate(const int *src, int n, int stride, int threshold, int damp, int *history)
{
    if (n <= 0 || stride <= 0 || damp <= 0) {
        return 0;
    }

    int total = 0;
    int level = 0;
    int t = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(src + i);

        if (v >= threshold) {
            level += v - threshold;
        } else {
            level -= (threshold - v + damp - 1) / damp;
        }

        if (level < 0) {
            level = 0;
        }

        history[t++] = level;
        total += level;
    }

    for (int i = 1; i < t; ++i) {
        if (history[i] < history[i - 1]) {
            total -= (history[i - 1] - history[i]) / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_accumulate(const int *src, int n, int stride,
                                  int threshold, int damp, int *history)
{
    if (n <= 0 || stride <= 0 || damp <= 0) {
        return 0;
    }

    int total = 0;
    int level = 0;
    int t = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(src + i);

        if (v >= threshold) {
            level += v - threshold;
        } else {
            level -= (threshold - v + damp - 1) / damp;
        }

        if (level < 0) {
            level = 0;
        }

        history[t++] = level;
        total += level;
    }

    if (t > 1) {
        int len = t - 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 1;
        int vlmax_i = (int)vlmax;
        for (; i + vlmax_i <= t; i += vlmax_i) {
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(history + i),
                                                   vlmax);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(
                (const int32_t *)(history + i - 1), vlmax);

            vbool32_t mdec = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vlmax);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprev, vcur, vlmax);
            vint32m1_t vadj = __riscv_vsra_vx_i32m1(vdiff, 1, vlmax);
            vadj = __riscv_vmerge_vxm_i32m1(vadj, 0, mdec, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadj, vlmax);
        }
        if (i < t) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(t - i));
            vint32m1_t vcur =
                __riscv_vle32_v_i32m1((const int32_t *)(history + i), vl);
            vint32m1_t vprev =
                __riscv_vle32_v_i32m1((const int32_t *)(history + i - 1), vl);

            vbool32_t mdec = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprev, vcur, vl);
            vint32m1_t vadj = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
            vadj = __riscv_vmerge_vxm_i32m1(vadj, 0, mdec, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadj, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t tmp[1];
        size_t vl_one = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(tmp, vred, vl_one);
        total -= (int)tmp[0];
    }

    return total;
}
