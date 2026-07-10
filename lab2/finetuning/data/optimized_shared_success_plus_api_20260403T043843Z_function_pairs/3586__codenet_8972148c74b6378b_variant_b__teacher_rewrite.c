/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3586
 * Dataset record id: teacher::codenet_8972148c74b6378b_variant_b::grounded_direct_v1
 * sample_id: codenet_8972148c74b6378b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int block_misplaced_score(const int *a, const int *b, int rows, int cols, int block_h, int block_w) {
    if (a == 0 || b == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int exact_hits = 0;
    int block_hits = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            int v = a[idx];

            if (v == b[idx]) {
                exact_hits++;
                continue;
            }

            int block_row_start = (i / block_h) * block_h;
            int block_col_start = (j / block_w) * block_w;
            int block_row_end = block_row_start + block_h;
            int block_col_end = block_col_start + block_w;

            if (block_row_end > rows) block_row_end = rows;
            if (block_col_end > cols) block_col_end = cols;

            int found = 0;
            for (int r = block_row_start; r < block_row_end && !found; ++r) {
                for (int c = block_col_start; c < block_col_end; ++c) {
                    if (r == i && c == j) {
                        continue;
                    }
                    if (b[r * cols + c] == v) {
                        block_hits++;
                        found = 1;
                        break;
                    }
                }
            }
        }
    }

    return block_hits - exact_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_misplaced_score(const int *a, const int *b, int rows, int cols, int block_h, int block_w)
{
    if (a == 0 || b == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int exact_hits = 0;
    int block_hits = 0;

    const int32_t *a32 = (const int32_t *)a;
    const int32_t *b32 = (const int32_t *)b;

    for (int i = 0; i < rows; ++i) {
        const int row_base = i * cols;
        const int block_row_start = (i / block_h) * block_h;
        int block_row_end = block_row_start + block_h;
        if (block_row_end > rows) block_row_end = rows;

        for (int j = 0; j < cols; ++j) {
            const int idx = row_base + j;
            const int v = (int)a32[idx];

            if (v == (int)b32[idx]) {
                exact_hits++;
                continue;
            }

            const int block_col_start = (j / block_w) * block_w;
            int block_col_end = block_col_start + block_w;
            if (block_col_end > cols) block_col_end = cols;

            int found = 0;
            for (int r = block_row_start; r < block_row_end && !found; ++r) {
                const int rbase = r * cols;

                if (r == i) {
                    int c = block_col_start;
                    const int seg_end0 = j;
                    while (c < seg_end0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(seg_end0 - c));
                        vint32m1_t vb = __riscv_vle32_v_i32m1(b32 + rbase + c, vl);
                        vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vb, (int32_t)v, vl);
                        if (__riscv_vfirst_m_b32(eq, vl) >= 0) {
                            found = 1;
                            break;
                        }
                        c += (int)vl;
                    }
                    if (found) break;

                    c = j + 1;
                    const int seg_end1 = block_col_end;
                    while (c < seg_end1) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(seg_end1 - c));
                        vint32m1_t vb = __riscv_vle32_v_i32m1(b32 + rbase + c, vl);
                        vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vb, (int32_t)v, vl);
                        if (__riscv_vfirst_m_b32(eq, vl) >= 0) {
                            found = 1;
                            break;
                        }
                        c += (int)vl;
                    }
                } else {
                    int c = block_col_start;
                    const int seg_end = block_col_end;
                    while (c < seg_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(seg_end - c));
                        vint32m1_t vb = __riscv_vle32_v_i32m1(b32 + rbase + c, vl);
                        vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vb, (int32_t)v, vl);
                        if (__riscv_vfirst_m_b32(eq, vl) >= 0) {
                            found = 1;
                            break;
                        }
                        c += (int)vl;
                    }
                }
            }

            if (found) {
                block_hits++;
            }
        }
    }

    return block_hits - exact_hits;
}
