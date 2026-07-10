/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4277
 * Dataset record id: teacher::codenet_a4549989549cd97f_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4549989549cd97f_simple_seed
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
long long dp(int n, const int *a, long long memo[21][n]) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= 20; j++) {
            memo[j][i] = 0;
        }
    }
    memo[0][a[0]] = 1;
    return memo[0][a[0]];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long dp(int n, const int *a, long long memo[21][n]) {
    for (int j = 0; j <= 20; j++) {
        int64_t *row = (int64_t *)memo[j];
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(row + i, vz, vl);
            i += (int)vl;
        }
    }
    memo[0][a[0]] = 1;
    return memo[0][a[0]];
}
