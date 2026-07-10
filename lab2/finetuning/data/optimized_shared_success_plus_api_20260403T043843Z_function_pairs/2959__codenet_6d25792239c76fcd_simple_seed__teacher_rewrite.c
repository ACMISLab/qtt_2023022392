/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2959
 * Dataset record id: teacher::codenet_6d25792239c76fcd_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d25792239c76fcd_simple_seed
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
long long codenet_simple_seed_v2(int *restrict a, int rows, int cols, const int *restrict l_idx, const int *restrict r_idx) {
    long long res = 0;
    for (int i = 0; i < rows; ++i) {
        int l = l_idx[i];
        int r = r_idx[i];
        int len = r - l + 1;
        int active = (len >= 3);

        res += active ? (long long)a[i * cols + 2] * (long long)len : 0;

        int start = active ? l : 0;
        int end = active ? r : -1;
        for (int j = start; j <= end; ++j) {
            a[i * cols + j] = 0;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long codenet_simple_seed_v2(int *restrict a, int rows, int cols, const int *restrict l_idx, const int *restrict r_idx)
{
    long long res = 0;
    for (int i = 0; i < rows; ++i) {
        int l = l_idx[i];
        int r = r_idx[i];
        int len = r - l + 1;
        int active = (len >= 3);

        if (!active) {
            continue;
        }

        int *row = a + i * cols;
        res += (long long)row[2] * (long long)len;

        for (int j = l; j <= r; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r - j + 1));
            __riscv_vse32_v_i32m1(row + j, __riscv_vmv_v_x_i32m1(0, vl), vl);
            j += (int)vl;
        }
    }
    return res;
}
