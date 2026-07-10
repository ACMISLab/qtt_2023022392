/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4649
 * Dataset record id: teacher::codenet_b3cd83169e3290c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_b3cd83169e3290c2_simple_seed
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
void build_simple_result(const int *a, int n, long long result[101][21]) {
    for (int i = 0; i < 101; ++i) {
        for (int j = 0; j < 21; ++j) {
            result[i][j] = 0;
        }
    }
    if (n <= 1) {
        return;
    }
    if (a[1] >= 0 && a[1] < 21) {
        result[1][a[1]] = 1;
    }
    for (int i = 2; i < n && i < 101; ++i) {
        int v = a[i];
        if (v >= 0 && v < 21) {
            result[i][v] = result[i - 1][v] + 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_simple_result(const int *a, int n, long long result[101][21])
{
    int64_t *dst = (int64_t *)(void *)&result[0][0];
    size_t total = (size_t)101 * (size_t)21;
    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e64m2(total - idx);
        vint64m2_t z = __riscv_vmv_v_x_i64m2((int64_t)0, vl);
        __riscv_vse64_v_i64m2(dst + idx, z, vl);
        idx += vl;
    }

    if (n <= 1) {
        return;
    }

    {
        int v1 = a[1];
        if ((unsigned)v1 < 21u) {
            result[1][v1] = 1;
        }
    }

    for (int i = 2; i < n && i < 101; ++i) {
        int v = a[i];
        if ((unsigned)v < 21u) {
            result[i][v] = result[i - 1][v] + 1;
        }
    }
}
