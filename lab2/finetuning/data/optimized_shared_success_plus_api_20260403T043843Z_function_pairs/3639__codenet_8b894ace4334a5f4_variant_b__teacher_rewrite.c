/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3639
 * Dataset record id: teacher::codenet_8b894ace4334a5f4_variant_b::grounded_direct_v1
 * sample_id: codenet_8b894ace4334a5f4_variant_b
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
int locate_exact_block_match(const int *matrix, int rows, int cols,
                             const int *pattern, int prow, int pcol,
                             int *match_row, int *match_col) {
    if (matrix == 0 || pattern == 0 || rows <= 0 || cols <= 0 || prow <= 0 || pcol <= 0) {
        return 0;
    }
    if (prow > rows || pcol > cols) {
        return 0;
    }

    int r = 0;
    while (r <= rows - prow) {
        int c = 0;
        while (c <= cols - pcol) {
            int pr = 0;
            int ok = 1;

            while (pr < prow && ok) {
                const int *mrow = matrix + (r + pr) * cols + c;
                const int *prow_ptr = pattern + pr * pcol;
                int pc = 0;

                while (pc < pcol) {
                    if (mrow[pc] != prow_ptr[pc]) {
                        ok = 0;
                        break;
                    }
                    pc++;
                }
                pr++;
            }

            if (ok) {
                if (match_row != 0) {
                    *match_row = r;
                }
                if (match_col != 0) {
                    *match_col = c;
                }
                return 1;
            }

            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_exact_block_match(const int *matrix, int rows, int cols, const int *pattern, int prow, int pcol, int *match_row, int *match_col)
{
    if (matrix == 0 || pattern == 0 || rows <= 0 || cols <= 0 || prow <= 0 || pcol <= 0) {
        return 0;
    }
    if (prow > rows || pcol > cols) {
        return 0;
    }

    for (int r = 0; r <= rows - prow; ++r) {
        for (int c = 0; c <= cols - pcol; ++c) {
            int ok = 1;

            for (int pr = 0; pr < prow && ok; ++pr) {
                const int *mrow = matrix + (r + pr) * cols + c;
                const int *prow_ptr = pattern + pr * pcol;
                int pc = 0;

                while (pc < pcol) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(pcol - pc));
                    vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(mrow + pc), vl);
                    vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prow_ptr + pc), vl);
                    vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vm, vp, vl);
                    if (__riscv_vfirst_m_b32(mm, vl) >= 0) {
                        ok = 0;
                        break;
                    }
                    pc += (int)vl;
                }
            }

            if (ok) {
                if (match_row != 0) {
                    *match_row = r;
                }
                if (match_col != 0) {
                    *match_col = c;
                }
                return 1;
            }
        }
    }

    return 0;
}
