/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0444
 * Dataset record id: teacher::codenet_0a5dfa48f061a73b_variant_b::grounded_direct_v1
 * sample_id: codenet_0a5dfa48f061a73b_variant_b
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
void odd_even_block_relax(int *matrix, int rows, int cols, int max_passes)
{
    int pass;

    if (matrix == 0 || rows <= 0 || cols <= 0 || max_passes <= 0) {
        return;
    }

    for (pass = 0; pass < max_passes; ++pass) {
        int changed = 0;
        int r;
        int c;
        int phase = pass & 1;

        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            for (c = phase; c + 1 < cols; c += 2) {
                int a = base + c;
                int b = a + 1;
                if (matrix[a] > matrix[b]) {
                    int tmp = matrix[a];
                    matrix[a] = matrix[b];
                    matrix[b] = tmp;
                    changed = 1;
                }
            }
        }

        phase ^= 1;
        for (c = 0; c < cols; ++c) {
            for (r = phase; r + 1 < rows; r += 2) {
                int a = r * cols + c;
                int b = a + cols;
                if (matrix[a] > matrix[b]) {
                    int tmp = matrix[a];
                    matrix[a] = matrix[b];
                    matrix[b] = tmp;
                    changed = 1;
                }
            }
        }

        for (r = 0; r + 1 < rows; r += 2) {
            int row0 = r * cols;
            int row1 = row0 + cols;
            for (c = 0; c + 1 < cols; c += 2) {
                int i00 = row0 + c;
                int i01 = i00 + 1;
                int i10 = row1 + c;
                int i11 = i10 + 1;

                int v00 = matrix[i00];
                int v01 = matrix[i01];
                int v10 = matrix[i10];
                int v11 = matrix[i11];
                int avg = (int)(((long long)v00 + v01 + v10 + v11) / 4);

                int n00 = (3 * v00 + avg) / 4;
                int n01 = (3 * v01 + avg) / 4;
                int n10 = (3 * v10 + avg) / 4;
                int n11 = (3 * v11 + avg) / 4;

                if (n00 != v00 || n01 != v01 || n10 != v10 || n11 != v11) {
                    changed = 1;
                }

                matrix[i00] = n00;
                matrix[i01] = n01;
                matrix[i10] = n10;
                matrix[i11] = n11;
            }
        }

        if (!changed) {
            break;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void odd_even_block_relax(int *matrix, int rows, int cols, int max_passes)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || max_passes <= 0) {
        return;
    }

    for (int pass = 0; pass < max_passes; ++pass) {
        int changed = 0;
        int phase = pass & 1;

        for (int r = 0; r < rows; ++r) {
            int startc = phase;
            int pairs = (cols - startc) / 2;
            if (pairs <= 0) {
                continue;
            }

            int *row_ptr = matrix + r * cols + startc;
            int p = 0;
            while (p < pairs) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - p));
                vint32m1x2_t vseg = __riscv_vlseg2e32_v_i32m1x2(row_ptr + 2 * p, vl);
                vint32m1_t va = vseg.__val[0];
                vint32m1_t vb = vseg.__val[1];

                vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(va, vb, vl);
                if (__riscv_vcpop_m_b32(m, vl) != 0) {
                    changed = 1;
                }

                vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vb, vl);
                vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vl);
                __riscv_vsseg2e32_v_i32m1x2(row_ptr + 2 * p, (vint32m1x2_t){vmin, vmax}, vl);
                p += (int)vl;
            }
        }

        phase ^= 1;
        if (rows >= 2) {
            ptrdiff_t row_stride_bytes = (ptrdiff_t)(2 * (ptrdiff_t)cols) * (ptrdiff_t)sizeof(int);

            for (int c = 0; c < cols; ++c) {
                int pairs = (rows - phase) / 2;
                if (pairs <= 0) {
                    continue;
                }

                int *col_a = matrix + phase * cols + c;
                int *col_b = col_a + cols;
                int p = 0;
                while (p < pairs) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - p));
                    int *pa = col_a + (ptrdiff_t)p * (ptrdiff_t)(2 * cols);
                    int *pb = col_b + (ptrdiff_t)p * (ptrdiff_t)(2 * cols);

                    vint32m1_t va = __riscv_vlse32_v_i32m1(pa, row_stride_bytes, vl);
                    vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, row_stride_bytes, vl);

                    vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(va, vb, vl);
                    if (__riscv_vcpop_m_b32(m, vl) != 0) {
                        changed = 1;
                    }

                    vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vb, vl);
                    vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vl);
                    __riscv_vsse32_v_i32m1(pa, row_stride_bytes, vmin, vl);
                    __riscv_vsse32_v_i32m1(pb, row_stride_bytes, vmax, vl);
                    p += (int)vl;
                }
            }
        }

        for (int r = 0; r + 1 < rows; r += 2) {
            int row0 = r * cols;
            int row1 = row0 + cols;

            for (int c = 0; c + 1 < cols; c += 2) {
                int i00 = row0 + c;
                int i01 = i00 + 1;
                int i10 = row1 + c;
                int i11 = i10 + 1;

                int v00 = matrix[i00];
                int v01 = matrix[i01];
                int v10 = matrix[i10];
                int v11 = matrix[i11];
                int avg = (int)(((long long)v00 + v01 + v10 + v11) / 4);

                int n00 = (int)(((long long)3 * v00 + avg) / 4);
                int n01 = (int)(((long long)3 * v01 + avg) / 4);
                int n10 = (int)(((long long)3 * v10 + avg) / 4);
                int n11 = (int)(((long long)3 * v11 + avg) / 4);

                if (n00 != v00 || n01 != v01 || n10 != v10 || n11 != v11) {
                    changed = 1;
                }

                matrix[i00] = n00;
                matrix[i01] = n01;
                matrix[i10] = n10;
                matrix[i11] = n11;
            }
        }

        if (!changed) {
            break;
        }
    }
}
