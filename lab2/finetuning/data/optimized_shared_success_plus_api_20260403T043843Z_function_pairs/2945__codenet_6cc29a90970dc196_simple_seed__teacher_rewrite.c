/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2945
 * Dataset record id: teacher::codenet_6cc29a90970dc196_simple_seed::grounded_direct_v1
 * sample_id: codenet_6cc29a90970dc196_simple_seed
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
void simple_seed(const int *a, long long result[101][21]) {
    for (int i = 0; i < 101; ++i) {
        for (int j = 0; j < 21; ++j) {
            result[i][j] = 0;
        }
    }
    result[1][a[1]] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *a, long long result[101][21])
{
    int64_t *p = (int64_t *)(void *)&result[0][0];
    size_t remaining = (size_t)(101 * 21);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e64m1(remaining);
        vint64m1_t zeros = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
        __riscv_vse64_v_i64m1(p, zeros, vl);
        p += vl;
        remaining -= vl;
    }

    result[1][a[1]] = 1;
}
