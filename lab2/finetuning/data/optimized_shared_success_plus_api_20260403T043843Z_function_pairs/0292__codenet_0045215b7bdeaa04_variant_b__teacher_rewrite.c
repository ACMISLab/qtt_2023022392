/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0292
 * Dataset record id: teacher::codenet_0045215b7bdeaa04_variant_b::grounded_direct_v1
 * sample_id: codenet_0045215b7bdeaa04_variant_b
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
int match_matrix_block_with_wildcard(const int *matrix, int rows, int cols,
                                     const int *pattern, int pr, int pc,
                                     int wildcard, int *out_row, int *out_col)
{
    if (!matrix || !pattern || rows <= 0 || cols <= 0 || pr <= 0 || pc <= 0) {
        return 0;
    }

    int r = 0;
    while (r <= rows - pr) {
        if (cols >= pc) {
            int c = 0;
            do {
                int i = 0;
                int matched = 1;

                while (i < pr && matched) {
                    int j = 0;
                    while (j < pc) {
                        int pv = pattern[i * pc + j];
                        int mv = matrix[(r + i) * cols + (c + j)];
                        if (pv != wildcard && mv != pv) {
                            matched = 0;
                            break;
                        }
                        j++;
                    }
                    i++;
                }

                if (matched) {
                    if (out_row) {
                        *out_row = r;
                    }
                    if (out_col) {
                        *out_col = c;
                    }
                    return 1;
                }
            } while (++c <= cols - pc);
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int match_matrix_block_with_wildcard(const int *matrix, int rows, int cols, const int *pattern, int pr, int pc, int wildcard, int *out_row, int *out_col)
{
    if (!matrix || !pattern || rows <= 0 || cols <= 0 || pr <= 0 || pc <= 0) {
        return 0;
    }

    int r = 0;
    while (r <= rows - pr) {
        if (cols >= pc) {
            int c = 0;
            do {
                int i = 0;
                int matched = 1;

                while (i < pr && matched) {
                    const int *prow = pattern + i * pc;
                    const int *mrow = matrix + (r + i) * cols + c;
                    int j = 0;
                    while (j < pc) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(pc - j));
                        vint32m1_t pv = __riscv_vle32_v_i32m1(prow + j, vl);
                        vint32m1_t mv = __riscv_vle32_v_i32m1(mrow + j, vl);

                        vbool32_t p_is_wild = __riscv_vmseq_vx_i32m1_b32(pv, wildcard, vl);
                        vbool32_t mv_ne_pv = __riscv_vmsne_vv_i32m1_b32(mv, pv, vl);
                        vbool32_t mismatch = __riscv_vmandn_mm_b32(mv_ne_pv, p_is_wild, vl);
                        if (__riscv_vcpop_m_b32(mismatch, vl) != 0) {
                            matched = 0;
                            break;
                        }

                        j += (int)vl;
                    }

                    i++;
                }

                if (matched) {
                    if (out_row) {
                        *out_row = r;
                    }
                    if (out_col) {
                        *out_col = c;
                    }
                    return 1;
                }
            } while (++c <= cols - pc);
        }
        r++;
    }

    return 0;
}
