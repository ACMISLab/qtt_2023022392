/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5797
 * Dataset record id: teacher::codenet_f185b8a16cb7ad4a_simple_seed::grounded_direct_v1
 * sample_id: codenet_f185b8a16cb7ad4a_simple_seed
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
int score_and_zero_runs(int rows, int cols,
                        int t[restrict rows][cols],
                        const int run_len[restrict rows][cols]) {
    int score = 0;
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            int len = run_len[row][col];
            int active = (len > 2);
            score += active ? t[row][col] * len : 0;
            int zero_len = active ? len : 0;
            if (zero_len > cols - col) {
                zero_len = cols - col;
            }
            for (int i = 0; i < zero_len; ++i) {
                t[row][col + i] = 0;
            }
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_and_zero_runs(int rows, int cols, int t[restrict rows][cols], const int run_len[restrict rows][cols])
{
    int score = 0;

    for (int row = 0; row < rows; ++row) {
        int *trow = t[row];
        const int *rrow = run_len[row];
        for (int col = 0; col < cols; ++col) {
            int len = rrow[col];
            if (len > 2) {
                score += trow[col] * len;

                int remaining = cols - col;
                int zero_len = (len < remaining) ? len : remaining;
                int32_t *dst = (int32_t *)(trow + col);
                for (int n = zero_len; n > 0; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                    __riscv_vse32_v_i32m1(dst, __riscv_vmv_v_x_i32m1(0, vl), vl);
                    dst += vl;
                    n -= (int)vl;
                }
            }
        }
    }

    return score;
}
