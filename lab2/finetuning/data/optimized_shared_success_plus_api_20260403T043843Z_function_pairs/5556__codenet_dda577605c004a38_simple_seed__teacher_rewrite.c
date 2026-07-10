/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5556
 * Dataset record id: teacher::codenet_dda577605c004a38_simple_seed::grounded_direct_v1
 * sample_id: codenet_dda577605c004a38_simple_seed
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
int simple_seed(int *restrict a, int l) {
    for (int i = 0; i + 1 < l; ++i) {
        for (int j = i + 1; j < l; ++j) {
            if (a[j] < a[i]) {
                int t = a[i];
                a[i] = a[j];
                a[j] = t;
            }
        }
    }

    int maxv = 0;
    int minv = 0;
    for (int i = 0; i < l; ++i) {
        maxv = maxv * 10 + a[l - 1 - i];
        minv = minv * 10 + a[i];
    }
    return maxv - minv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict a, int l)
{
    for (int i = 0; i + 1 < l; ++i) {
        int ai = a[i];
        for (int j = i + 1; j < l; ++j) {
            int aj = a[j];
            if (aj < ai) {
                a[i] = aj;
                a[j] = ai;
                ai = aj;
            }
        }
    }

    if (l <= 1) {
        return 0;
    }

    int32_t pow10[l];
    pow10[0] = 1;
    for (int i = 1; i < l; ++i) {
        pow10[i] = pow10[i - 1] * 10;
    }

    int32_t diff[l];
    for (int i = 0; i < l; ++i) {
        diff[i] = pow10[i] - pow10[l - 1 - i];
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)l);
    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)a, vl);
    vint32m1_t vdiff = __riscv_vle32_v_i32m1(diff, vl);
    vint32m1_t vprod = __riscv_vmul_vv_i32m1(va, vdiff, vl);
    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vprod, vacc0, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
