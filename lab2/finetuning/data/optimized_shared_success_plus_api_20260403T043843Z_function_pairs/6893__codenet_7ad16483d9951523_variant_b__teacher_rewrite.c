/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6893
 * Dataset record id: teacher::codenet_7ad16483d9951523_variant_b::grounded_direct_v1
 * sample_id: codenet_7ad16483d9951523_variant_b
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
void merge_rows_with_block_neighborhood(const int *matrix, int rows, int cols, int stride, int row_a, int row_b, int *merged, int *neighbor_sum) {
    if (matrix == 0 || merged == 0 || neighbor_sum == 0) return;
    if (rows <= 0 || cols <= 0 || stride < cols) return;

    if (row_a < 0) row_a = 0;
    if (row_b < 0) row_b = 0;
    if (row_a >= rows) row_a = rows - 1;
    if (row_b >= rows) row_b = rows - 1;

    int top = row_a < row_b ? row_a : row_b;
    int bottom = row_a < row_b ? row_b : row_a;

    const int *a = matrix + top * stride;
    const int *b = matrix + bottom * stride;

    int ia = 0;
    int ib = 0;
    int k = 0;

    while (ia < cols && ib < cols) {
        int va = a[ia];
        int vb = b[ib];
        if (va <= vb) {
            merged[k++] = va;
            ia++;
        } else {
            merged[k++] = vb;
            ib++;
        }
    }

    while (ia < cols) {
        merged[k++] = a[ia++];
    }

    while (ib < cols) {
        merged[k++] = b[ib++];
    }

    int block_start = 0;
    while (block_start < cols) {
        int block_end = block_start + 4;
        if (block_end > cols) block_end = cols;

        int c = block_start;
        while (c < block_end) {
            int sum = merged[c];
            int r = top - 1;
            while (r <= bottom + 1) {
                if (r >= 0 && r < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += matrix[r * stride + cc];
                        }
                        cc++;
                    }
                }
                r++;
            }
            neighbor_sum[c] = sum;
            c++;
        }

        block_start = block_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_rows_with_block_neighborhood(const int *matrix, int rows, int cols, int stride, int row_a, int row_b, int *merged, int *neighbor_sum)
{
    if (matrix == 0 || merged == 0 || neighbor_sum == 0) return;
    if (rows <= 0 || cols <= 0 || stride < cols) return;

    if (row_a < 0) row_a = 0;
    if (row_b < 0) row_b = 0;
    if (row_a >= rows) row_a = rows - 1;
    if (row_b >= rows) row_b = rows - 1;

    int top = row_a < row_b ? row_a : row_b;
    int bottom = row_a < row_b ? row_b : row_a;

    const int *a = matrix + top * stride;
    const int *b = matrix + bottom * stride;

    int ia = 0;
    int ib = 0;
    int k = 0;

    while (ia < cols && ib < cols) {
        int va = a[ia];
        int vb = b[ib];
        if (va <= vb) {
            merged[k++] = va;
            ia++;
        } else {
            merged[k++] = vb;
            ib++;
        }
    }

    while (ia < cols) {
        merged[k++] = a[ia++];
    }

    while (ib < cols) {
        merged[k++] = b[ib++];
    }

    if (cols < 3) {
        for (int c = 0; c < cols; ++c) {
            int sum = merged[c];
            for (int r = top - 1; r <= bottom + 1; ++r) {
                if (r >= 0 && r < rows) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc >= 0 && cc < cols) {
                            sum += matrix[r * stride + cc];
                        }
                    }
                }
            }
            neighbor_sum[c] = sum;
        }
        return;
    }

    int row_start = top - 1;
    int row_end = bottom + 1;
    if (row_start < 0) row_start = 0;
    if (row_end >= rows) row_end = rows - 1;

    int c = 1;
    int interior_limit = cols - 1;
    while (c < interior_limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_limit - c));
        vint32m1_t acc = __riscv_vle32_v_i32m1(merged + c, vl);

        for (int r = row_start; r <= row_end; ++r) {
            const int *rowp = matrix + r * stride;
            vint32m1_t v_l = __riscv_vle32_v_i32m1(rowp + c - 1, vl);
            vint32m1_t v_m = __riscv_vle32_v_i32m1(rowp + c, vl);
            vint32m1_t v_r = __riscv_vle32_v_i32m1(rowp + c + 1, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_l, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_m, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_r, vl);
        }

        __riscv_vse32_v_i32m1(neighbor_sum + c, acc, vl);
        c += (int)vl;
    }

    {
        int c0 = 0;
        int sum0 = merged[c0];
        for (int r = row_start; r <= row_end; ++r) {
            const int *rowp = matrix + r * stride;
            sum0 += rowp[0];
            sum0 += rowp[1];
        }
        neighbor_sum[c0] = sum0;
    }

    {
        int c1 = cols - 1;
        int sum1 = merged[c1];
        for (int r = row_start; r <= row_end; ++r) {
            const int *rowp = matrix + r * stride;
            sum1 += rowp[c1 - 1];
            sum1 += rowp[c1];
        }
        neighbor_sum[c1] = sum1;
    }
}
