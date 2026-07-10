/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0521
 * Dataset record id: teacher::codenet_105fb028ac453c06_variant_b::grounded_direct_v1
 * sample_id: codenet_105fb028ac453c06_variant_b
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
int insert_neighbor_blend_row(const int *matrix, int rows, int cols, int pos, int *out_matrix)
{
    int r;
    int c;

    if (out_matrix == 0 || rows < 0 || cols <= 0 || pos < 0 || pos > rows) {
        return -1;
    }
    if (rows > 0 && matrix == 0) {
        return -1;
    }

    r = 0;
    while (r < pos) {
        c = 0;
        while (c < cols) {
            out_matrix[r * cols + c] = matrix[r * cols + c];
            c++;
        }
        r++;
    }

    c = 0;
    while (c < cols) {
        if (rows == 0) {
            out_matrix[c] = 0;
        } else {
            int upper = (pos > 0) ? (pos - 1) : 0;
            int lower = (pos < rows) ? pos : (rows - 1);
            int left = (c > 0) ? (c - 1) : c;
            int right = (c + 1 < cols) ? (c + 1) : c;

            int center = matrix[upper * cols + c] + matrix[lower * cols + c];
            int side = matrix[upper * cols + left]
                     + matrix[upper * cols + right]
                     + matrix[lower * cols + left]
                     + matrix[lower * cols + right];

            out_matrix[pos * cols + c] = (2 * center + side) / 6;
        }
        c++;
    }

    r = pos;
    while (r < rows) {
        c = 0;
        while (c < cols) {
            out_matrix[(r + 1) * cols + c] = matrix[r * cols + c];
            c++;
        }
        r++;
    }

    return rows + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insert_neighbor_blend_row(const int *matrix, int rows, int cols, int pos, int *out_matrix)
{
    int r;
    int c;

    if (out_matrix == 0 || rows < 0 || cols <= 0 || pos < 0 || pos > rows) {
        return -1;
    }
    if (rows > 0 && matrix == 0) {
        return -1;
    }

    r = 0;
    while (r < pos) {
        const int *src = matrix + r * cols;
        int *dst = out_matrix + r * cols;
        int offset = 0;
        int remaining = cols;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + offset, vl);
            __riscv_vse32_v_i32m1(dst + offset, v, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
        r++;
    }

    if (rows == 0) {
        int *dst = out_matrix + pos * cols;
        int offset = 0;
        int remaining = cols;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + offset, vz, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    } else {
        int upper = (pos > 0) ? (pos - 1) : 0;
        int lower = (pos < rows) ? pos : (rows - 1);
        const int *upper_row = matrix + upper * cols;
        const int *lower_row = matrix + lower * cols;
        int *out_row = out_matrix + pos * cols;

        if (cols == 1) {
            int center = upper_row[0] + lower_row[0];
            int side = upper_row[0] + upper_row[0] + lower_row[0] + lower_row[0];
            out_row[0] = (2 * center + side) / 6;
        } else if (cols == 2) {
            for (c = 0; c < 2; ++c) {
                int left = 0;
                int right = 1;
                int center = upper_row[c] + lower_row[c];
                int side = upper_row[left] + upper_row[right] + lower_row[left] + lower_row[right];
                out_row[c] = (2 * center + side) / 6;
            }
        } else {
            int center0 = upper_row[0] + lower_row[0];
            int side0 = upper_row[0] + upper_row[1] + lower_row[0] + lower_row[1];
            out_row[0] = (2 * center0 + side0) / 6;

            int offset = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t u = __riscv_vle32_v_i32m1(upper_row + offset, vl);
                vint32m1_t l = __riscv_vle32_v_i32m1(lower_row + offset, vl);
                vint32m1_t uL = __riscv_vle32_v_i32m1(upper_row + offset - 1, vl);
                vint32m1_t uR = __riscv_vle32_v_i32m1(upper_row + offset + 1, vl);
                vint32m1_t lL = __riscv_vle32_v_i32m1(lower_row + offset - 1, vl);
                vint32m1_t lR = __riscv_vle32_v_i32m1(lower_row + offset + 1, vl);

                vint32m1_t center = __riscv_vadd_vv_i32m1(u, l, vl);
                vint32m1_t side = __riscv_vadd_vv_i32m1(uL, uR, vl);
                side = __riscv_vadd_vv_i32m1(side, lL, vl);
                side = __riscv_vadd_vv_i32m1(side, lR, vl);

                vint32m1_t num = __riscv_vadd_vv_i32m1(center, center, vl);
                num = __riscv_vadd_vv_i32m1(num, side, vl);
                vint32m1_t outv = __riscv_vdiv_vx_i32m1(num, 6, vl);
                __riscv_vse32_v_i32m1(out_row + offset, outv, vl);

                offset += (int)vl;
                remaining -= (int)vl;
            }

            int last = cols - 1;
            int centerN = upper_row[last] + lower_row[last];
            int sideN = upper_row[last - 1] + upper_row[last] + lower_row[last - 1] + lower_row[last];
            out_row[last] = (2 * centerN + sideN) / 6;
        }
    }

    r = pos;
    while (r < rows) {
        const int *src = matrix + r * cols;
        int *dst = out_matrix + (r + 1) * cols;
        int offset = 0;
        int remaining = cols;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + offset, vl);
            __riscv_vse32_v_i32m1(dst + offset, v, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
        r++;
    }

    return rows + 1;
}
