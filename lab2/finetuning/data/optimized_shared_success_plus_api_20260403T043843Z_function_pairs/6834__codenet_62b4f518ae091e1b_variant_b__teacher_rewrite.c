/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6834
 * Dataset record id: teacher::codenet_62b4f518ae091e1b_variant_b::grounded_direct_v1
 * sample_id: codenet_62b4f518ae091e1b_variant_b
 * split: val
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
int matrix_block_relax(int *mat, int rows, int cols, int block_rows, int block_cols, int max_rounds)
{
    if (!mat || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0 || max_rounds <= 0) {
        return 0;
    }

    int rounds = 0;
    for (int round = 0; round < max_rounds; ++round) {
        int changed = 0;

        for (int br = 0; br < rows; br += block_rows) {
            int r_end = br + block_rows;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += block_cols) {
                int c_end = bc + block_cols;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int r = br; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = bc; c + 1 < c_end; ++c) {
                        int left = base + c;
                        int right = left + 1;
                        if (mat[left] > mat[right]) {
                            int tmp = mat[left];
                            mat[left] = mat[right];
                            mat[right] = tmp;
                            changed = 1;
                        }
                    }
                }

                for (int c = bc; c < c_end; ++c) {
                    for (int r = br; r + 1 < r_end; ++r) {
                        int up = r * cols + c;
                        int down = up + cols;
                        if (mat[up] > mat[down]) {
                            int tmp = mat[up];
                            mat[up] = mat[down];
                            mat[down] = tmp;
                            changed = 1;
                        }
                    }
                }
            }
        }

        ++rounds;
        if (!changed) {
            break;
        }
    }

    return rounds;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_relax(int *mat, int rows, int cols, int block_rows, int block_cols, int max_rounds)
{
    if (!mat || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0 || max_rounds <= 0) {
        return 0;
    }

    int rounds = 0;
    for (int round = 0; round < max_rounds; ++round) {
        int changed = 0;

        for (int br = 0; br < rows; br += block_rows) {
            int r_end = br + block_rows;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += block_cols) {
                int c_end = bc + block_cols;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int r = br; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = bc; c + 1 < c_end; ++c) {
                        int left = base + c;
                        int right = left + 1;
                        if (mat[left] > mat[right]) {
                            int tmp = mat[left];
                            mat[left] = mat[right];
                            mat[right] = tmp;
                            changed = 1;
                        }
                    }
                }

                for (int r = br; r + 1 < r_end; ++r) {
                    int up_base = r * cols;
                    int down_base = (r + 1) * cols;

                    int c = bc;
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e32m4((size_t)(c_end - c));

                        vint32m4_t vup = __riscv_vle32_v_i32m4((const int32_t *)&mat[up_base + c], vl);
                        vint32m4_t vdown = __riscv_vle32_v_i32m4((const int32_t *)&mat[down_base + c], vl);

                        vbool8_t m = __riscv_vmsgt_vv_i32m4_b8(vup, vdown, vl);
                        if (__riscv_vcpop_m_b8(m, vl)) {
                            changed = 1;
                        }

                        vint32m4_t vmin = __riscv_vmin_vv_i32m4(vup, vdown, vl);
                        vint32m4_t vmax = __riscv_vmax_vv_i32m4(vup, vdown, vl);
                        __riscv_vse32_v_i32m4((int32_t *)&mat[up_base + c], vmin, vl);
                        __riscv_vse32_v_i32m4((int32_t *)&mat[down_base + c], vmax, vl);

                        c += (int)vl;
                    }
                }
            }
        }

        ++rounds;
        if (!changed) {
            break;
        }
    }

    return rounds;
}
