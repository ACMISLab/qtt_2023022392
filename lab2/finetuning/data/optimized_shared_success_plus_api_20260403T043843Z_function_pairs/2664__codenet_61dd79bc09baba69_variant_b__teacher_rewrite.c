/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2664
 * Dataset record id: teacher::codenet_61dd79bc09baba69_variant_b::grounded_direct_v1
 * sample_id: codenet_61dd79bc09baba69_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int append_rows_and_score_neighbors(int rows, int cols, int matrix[rows][cols], const int values[rows], int score[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int inserted = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        int *row = matrix[r];

        while (c < cols && row[c] != -1) {
            c++;
        }

        if (c < cols) {
            row[c] = values[r];

            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            int v = matrix[rr][cc];
                            if (v != -1) {
                                sum += v;
                            }
                        }
                        cc++;
                    }
                }
                rr++;
            }

            score[r][c] = sum;
            inserted++;
        }

        r++;
    }

    return inserted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int append_rows_and_score_neighbors(int rows, int cols, int matrix[rows][cols], const int values[rows], int score[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int inserted = 0;

    for (int r = 0; r < rows; ++r) {
        int *row = matrix[r];
        int c = 0;
        int found = -1;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
            const vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, -1, vl);
            const long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                found = c + (int)first;
                break;
            }
            c += (int)vl;
        }

        if (found < 0) {
            continue;
        }

        c = found;
        row[c] = values[r];

        int sum = 0;
        for (int rr = r - 1; rr <= r + 1; ++rr) {
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = matrix[rr][cc];
                if (v != -1) {
                    sum += v;
                }
            }
        }

        score[r][c] = sum;
        inserted++;
    }

    return inserted;
}
