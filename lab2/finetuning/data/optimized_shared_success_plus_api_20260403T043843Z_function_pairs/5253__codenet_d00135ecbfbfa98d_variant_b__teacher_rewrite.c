/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5253
 * Dataset record id: teacher::codenet_d00135ecbfbfa98d_variant_b::grounded_direct_v1
 * sample_id: codenet_d00135ecbfbfa98d_variant_b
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
int parse_matrix_and_neighbor_sum(const char *src, int rows, int cols, int *matrix, int *neighbor_sum) {
    if (src == 0 || matrix == 0 || neighbor_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int filled = 0;
    const char *p = src;

    while (filled < total && *p != '\0') {
        int sign = 1;
        int value = 0;

        while (*p != '\0' && ((*p < '0' || *p > '9') && *p != '-')) {
            p++;
        }

        if (*p == '-') {
            sign = -1;
            p++;
        }

        if (!(*p >= '0' && *p <= '9')) {
            continue;
        }

        while (*p >= '0' && *p <= '9') {
            value = value * 10 + (*p - '0');
            p++;
        }

        matrix[filled] = sign * value;
        filled++;
    }

    int parsed_count = filled;
    while (filled < total) {
        matrix[filled] = 0;
        filled++;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        sum += matrix[rr * cols + cc];
                    }
                    cc++;
                }
                rr++;
            }
            neighbor_sum[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    return parsed_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_matrix_and_neighbor_sum(const char *src, int rows, int cols, int *matrix, int *neighbor_sum)
{
    if (src == 0 || matrix == 0 || neighbor_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int filled = 0;
    const char *p = src;

    while (filled < total && *p != '\0') {
        int sign = 1;
        int value = 0;

        while (*p != '\0' && ((*p < '0' || *p > '9') && *p != '-')) {
            p++;
        }

        if (*p == '-') {
            sign = -1;
            p++;
        }

        if (!(*p >= '0' && *p <= '9')) {
            continue;
        }

        while (*p >= '0' && *p <= '9') {
            value = value * 10 + (*p - '0');
            p++;
        }

        matrix[filled] = sign * value;
        filled++;
    }

    int parsed_count = filled;

    while (filled < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - filled));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(matrix + filled, vzero, vl);
        filled += (int)vl;
    }

    int r = 0;
    while (r < rows) {
        int out_base = r * cols;
        int rr_start = (r > 0) ? (r - 1) : r;
        int rr_end = (r + 1 < rows) ? (r + 1) : r;

        if (cols == 1) {
            int sum = 0;
            int rr = rr_start;
            while (rr <= rr_end) {
                sum += matrix[rr * cols];
                rr++;
            }
            neighbor_sum[out_base] = sum;
            r++;
            continue;
        }

        int sum_left = 0;
        int rr = rr_start;
        while (rr <= rr_end) {
            int base = rr * cols;
            sum_left += matrix[base];
            sum_left += matrix[base + 1];
            rr++;
        }
        neighbor_sum[out_base] = sum_left;

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            rr = rr_start;
            while (rr <= rr_end) {
                int base = rr * cols;
                vint32m1_t vleft = __riscv_vle32_v_i32m1(matrix + base + c - 1, vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(matrix + base + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(matrix + base + c + 1, vl);
                vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                rr++;
            }

            __riscv_vse32_v_i32m1(neighbor_sum + out_base + c, vsum, vl);
            c += (int)vl;
        }

        int right_col = cols - 1;
        int sum_right = 0;
        rr = rr_start;
        while (rr <= rr_end) {
            int base = rr * cols;
            sum_right += matrix[base + right_col - 1];
            sum_right += matrix[base + right_col];
            rr++;
        }
        neighbor_sum[out_base + right_col] = sum_right;

        r++;
    }

    return parsed_count;
}
