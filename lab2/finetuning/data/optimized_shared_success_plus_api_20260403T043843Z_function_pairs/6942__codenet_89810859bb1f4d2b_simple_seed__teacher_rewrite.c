/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6942
 * Dataset record id: teacher::codenet_89810859bb1f4d2b_simple_seed::grounded_direct_v1
 * sample_id: codenet_89810859bb1f4d2b_simple_seed
 * split: val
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
int apply_delete_segments(int rows, int cols, int (*restrict puzzle)[cols], const int *restrict delete_start, const int *restrict delete_end) {
    int sum_score = 0;
    for (int i = 0; i < rows; ++i) {
        int start = delete_start[i];
        int len = delete_end[i];
        sum_score += (len != 0) ? puzzle[i][start] * len : 0;
        for (int j = start; j < start + len; ++j) {
            puzzle[i][j] = 0;
        }
    }
    if (sum_score == 0) return 0;
    return sum_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_delete_segments(int rows, int cols, int (*restrict puzzle)[cols], const int *restrict delete_start,
                          const int *restrict delete_end) {
    int sum_score = 0;
    for (int i = 0; i < rows; ++i) {
        int start = delete_start[i];
        int len = delete_end[i];

        if (len != 0) {
            sum_score += puzzle[i][start] * len;
        }

        if (len > 0) {
            int32_t *p = (int32_t *)&puzzle[i][start];
            int remaining = len;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
                vint32m8_t z = __riscv_vmv_v_x_i32m8(0, vl);
                __riscv_vse32_v_i32m8(p, z, vl);
                p += vl;
                remaining -= (int)vl;
            }
        }
    }
    if (sum_score == 0) {
        return 0;
    }
    return sum_score;
}
