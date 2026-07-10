/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5342
 * Dataset record id: teacher::codenet_d44f59819c4695af_variant_b::grounded_direct_v1
 * sample_id: codenet_d44f59819c4695af_variant_b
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
void compute_matrix_neighbor_score(const int *grid, int rows, int cols, int *row_ones, int *col_ones, int *score) {
    if (!grid || !row_ones || !col_ones || !score || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        row_ones[i] = 0;
    }
    for (int j = 0; j < cols; ++j) {
        col_ones[j] = 0;
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * cols;
        for (int j = 0; j < cols; ++j) {
            int v = (grid[base + j] != 0);
            row_ones[i] += v;
            col_ones[j] += v;
        }
    }

    for (int bi = 0; bi < rows; bi += 8) {
        int i_end = (bi + 8 < rows) ? (bi + 8) : rows;
        for (int bj = 0; bj < cols; bj += 8) {
            int j_end = (bj + 8 < cols) ? (bj + 8) : cols;
            for (int i = bi; i < i_end; ++i) {
                int base = i * cols;
                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < rows) ? (i + 1) : i;
                for (int j = bj; j < j_end; ++j) {
                    int c0 = (j > 0) ? (j - 1) : j;
                    int c1 = (j + 1 < cols) ? (j + 1) : j;
                    int neighborhood = 0;

                    for (int r = r0; r <= r1; ++r) {
                        int rbase = r * cols;
                        for (int c = c0; c <= c1; ++c) {
                            neighborhood += (grid[rbase + c] != 0);
                        }
                    }

                    score[base + j] = neighborhood + row_ones[i] + col_ones[j];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_matrix_neighbor_score(const int *grid, int rows, int cols, int *row_ones, int *col_ones, int *score)
{
    if (!grid || !row_ones || !col_ones || !score || rows <= 0 || cols <= 0) {
        return;
    }

    size_t total = (size_t)rows * (size_t)cols;
    int *bin = (int *)__builtin_malloc(total * sizeof(int));
    int *vert = (int *)__builtin_malloc((size_t)cols * sizeof(int));

    if (!bin || !vert) {
        if (bin) {
            __builtin_free(bin);
        }
        if (vert) {
            __builtin_free(vert);
        }

        for (int i = 0; i < rows; ++i) {
            row_ones[i] = 0;
        }
        for (int j = 0; j < cols; ++j) {
            col_ones[j] = 0;
        }

        for (int i = 0; i < rows; ++i) {
            int base = i * cols;
            for (int j = 0; j < cols; ++j) {
                int v = (grid[base + j] != 0);
                row_ones[i] += v;
                col_ones[j] += v;
            }
        }

        for (int i = 0; i < rows; ++i) {
            int base = i * cols;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            for (int j = 0; j < cols; ++j) {
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;
                int neighborhood = 0;

                for (int r = r0; r <= r1; ++r) {
                    int rbase = r * cols;
                    for (int c = c0; c <= c1; ++c) {
                        neighborhood += (grid[rbase + c] != 0);
                    }
                }

                score[base + j] = neighborhood + row_ones[i] + col_ones[j];
            }
        }
        return;
    }

    {
        size_t remaining = (size_t)cols;
        int32_t *p = (int32_t *)col_ones;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, v0, vl);
            p += vl;
            remaining -= vl;
        }
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * cols;
        int row_sum = 0;
        for (int j = 0; j < cols; ++j) {
            int v = (grid[base + j] != 0);
            bin[base + j] = v;
            row_sum += v;
            col_ones[j] += v;
        }
        row_ones[i] = row_sum;
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * cols;
        const int *r_prev = (i > 0) ? (bin + (i - 1) * cols) : 0;
        const int *r_curr = bin + base;
        const int *r_next = (i + 1 < rows) ? (bin + (i + 1) * cols) : 0;

        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(r_curr + j, vl);

            if (r_prev) {
                vint32m1_t vp = __riscv_vle32_v_i32m1(r_prev + j, vl);
                v = __riscv_vadd_vv_i32m1(v, vp, vl);
            }
            if (r_next) {
                vint32m1_t vn = __riscv_vle32_v_i32m1(r_next + j, vl);
                v = __riscv_vadd_vv_i32m1(v, vn, vl);
            }

            __riscv_vse32_v_i32m1(vert + j, v, vl);
            j += (int)vl;
        }

        {
            int row_add = row_ones[i];
            if (cols == 1) {
                score[base] = vert[0] + row_add + col_ones[0];
                continue;
            }

            score[base] = vert[0] + vert[1] + row_add + col_ones[0];

            j = 1;
            while (j < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));
                vint32m1_t vlft = __riscv_vle32_v_i32m1(vert + j - 1, vl);
                vint32m1_t vctr = __riscv_vle32_v_i32m1(vert + j, vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1(vert + j + 1, vl);

                vint32m1_t vscore = __riscv_vadd_vv_i32m1(vlft, vctr, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vrgt, vl);
                vscore = __riscv_vadd_vx_i32m1(vscore, row_add, vl);

                vint32m1_t vcol = __riscv_vle32_v_i32m1(col_ones + j, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vcol, vl);

                __riscv_vse32_v_i32m1(score + base + j, vscore, vl);
                j += (int)vl;
            }

            score[base + cols - 1] =
                vert[cols - 2] + vert[cols - 1] + row_add + col_ones[cols - 1];
        }
    }

    __builtin_free(vert);
    __builtin_free(bin);
}
