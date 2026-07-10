/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0630
 * Dataset record id: teacher::codenet_025ee7d9971549dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_025ee7d9971549dd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int compute_ans_gap(int *restrict t, int ll, int ansmax) {
    for (int i = 0; i < ll - 1; ++i) {
        int max_idx = i;
        for (int j = i + 1; j < ll; ++j) {
            if (t[j] > t[max_idx]) {
                max_idx = j;
            }
        }
        if (max_idx != i) {
            int tmp = t[i];
            t[i] = t[max_idx];
            t[max_idx] = tmp;
        }
    }

    int ansmin = 0;
    int k = 1;
    for (int i = 0; i < ll; ++i) {
        ansmin += k * t[i];
        k *= 10;
    }

    return ansmax - ansmin;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_ans_gap(int *restrict t, int ll, int ansmax)
{
    for (int i = 0; i < ll - 1; ++i) {
        int max_idx = i;
        for (int j = i + 1; j < ll; ++j) {
            if (t[j] > t[max_idx]) {
                max_idx = j;
            }
        }
        if (max_idx != i) {
            int tmp = t[i];
            t[i] = t[max_idx];
            t[max_idx] = tmp;
        }
    }

    int ansmin = 0;
    if (ll > 0) {
        int32_t pow10[ll];
        pow10[0] = 1;
        for (int i = 1; i < ll; ++i) {
            pow10[i] = pow10[i - 1] * 10;
        }

        size_t pos = 0;
        while (pos < (size_t)ll) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)ll - pos);
            vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)(t + pos), vl);
            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(pow10 + pos), vl);
            vint32m1_t vprod = __riscv_vmul_vv_i32m1(vt, vp, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vprod, __riscv_vmv_v_x_i32m1(0, vl), vl);
            ansmin += (int)__riscv_vmv_x_s_i32m1_i32(vred);
            pos += vl;
        }
    }

    return ansmax - ansmin;
}
