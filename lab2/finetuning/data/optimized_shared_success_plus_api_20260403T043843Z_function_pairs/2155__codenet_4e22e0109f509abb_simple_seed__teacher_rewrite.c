/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2155
 * Dataset record id: teacher::codenet_4e22e0109f509abb_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e22e0109f509abb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed_dp(const int *a, int n, int memo[][21]) {
    if (n <= 1) return;
    if (a[0] >= 0 && a[0] <= 20) memo[0][a[0]] = 1;

    for (int i = 1; i < n - 1; i++) {
        for (int j = 0; j <= 20; j++) {
            int add = j + a[i];
            int sub = j - a[i];
            if (add >= 0 && add <= 20) memo[i][add] += memo[i - 1][j];
            if (sub >= 0 && sub <= 20) memo[i][sub] += memo[i - 1][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp(const int *a, int n, int memo[][21])
{
    if (n <= 1) return;

    int a0 = a[0];
    if ((unsigned)a0 <= 20u) memo[0][a0] = 1;

    for (int i = 1; i < n - 1; i++) {
        int shift = a[i];
        if (shift < 0) shift = -shift;
        if (shift > 20) continue;

        int32_t *out = (int32_t *)memo[i];
        const int32_t *prev = (const int32_t *)memo[i - 1];

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        size_t len = (size_t)(21 - shift);

        size_t idx = 0;
        for (; idx + vlmax <= len; idx += vlmax) {
            vint32m1_t vout = __riscv_vle32_v_i32m1(out + shift + idx, vlmax);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + idx, vlmax);
            vout = __riscv_vadd_vv_i32m1(vout, vprev, vlmax);
            __riscv_vse32_v_i32m1(out + shift + idx, vout, vlmax);
        }
        if (idx < len) {
            size_t vl = len - idx;
            vint32m1_t vout = __riscv_vle32_v_i32m1(out + shift + idx, vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + idx, vl);
            vout = __riscv_vadd_vv_i32m1(vout, vprev, vl);
            __riscv_vse32_v_i32m1(out + shift + idx, vout, vl);
        }

        idx = 0;
        for (; idx + vlmax <= len; idx += vlmax) {
            vint32m1_t vout = __riscv_vle32_v_i32m1(out + idx, vlmax);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + shift + idx, vlmax);
            vout = __riscv_vadd_vv_i32m1(vout, vprev, vlmax);
            __riscv_vse32_v_i32m1(out + idx, vout, vlmax);
        }
        if (idx < len) {
            size_t vl = len - idx;
            vint32m1_t vout = __riscv_vle32_v_i32m1(out + idx, vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + shift + idx, vl);
            vout = __riscv_vadd_vv_i32m1(vout, vprev, vl);
            __riscv_vse32_v_i32m1(out + idx, vout, vl);
        }
    }
}
