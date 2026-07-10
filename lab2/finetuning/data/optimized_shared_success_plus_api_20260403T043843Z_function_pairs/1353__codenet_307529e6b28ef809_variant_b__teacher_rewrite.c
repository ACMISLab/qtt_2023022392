/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1353
 * Dataset record id: teacher::codenet_307529e6b28ef809_variant_b::grounded_direct_v1
 * sample_id: codenet_307529e6b28ef809_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int max_nonzero_run_block_score(const int *matrix, int rows, int cols, int block_rows, int block_cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int best_score = 0;
    int top = 0;

    while (top <= rows - block_rows) {
        int left = 0;
        while (left <= cols - block_cols) {
            int block_score = 0;
            int r = 0;

            while (r < block_rows) {
                int run = 0;
                int max_run = 0;
                int c = 0;

                while (c < block_cols) {
                    int value = matrix[(top + r) * cols + (left + c)];
                    if (value != 0) {
                        run++;
                        if (run > max_run) {
                            max_run = run;
                        }
                    } else {
                        run = 0;
                    }
                    c++;
                }

                block_score += max_run;
                r++;
            }

            if (block_score > best_score) {
                best_score = block_score;
            }
            left++;
        }
        top++;
    }

    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_nonzero_run_block_score(const int *matrix, int rows, int cols, int block_rows, int block_cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    int best_score = 0;

    int top = 0;
    while (top <= rows - block_rows) {
        int left = 0;
        while (left <= cols - block_cols) {
            int block_score = 0;

            int r = 0;
            while (r < block_rows) {
                const int32_t *rowptr = (const int32_t *)(const void *)(matrix + (top + r) * cols + left);

                int run = 0;
                int max_run = 0;

                int c = 0;
                while (c < block_cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(rowptr + c, vl);

                    vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                    long first_zero = __riscv_vfirst_m_b32(mz, vl);
                    if (first_zero < 0) {
                        run += (int)vl;
                        if (run > max_run) {
                            max_run = run;
                        }
                        c += (int)vl;
                        continue;
                    }

                    run += (int)first_zero;
                    if (run > max_run) {
                        max_run = run;
                    }
                    run = 0;

                    c += (int)first_zero + 1;
                }

                block_score += max_run;
                r++;
            }

            if (block_score > best_score) {
                best_score = block_score;
            }
            left++;
        }
        top++;
    }

    return best_score;
}
