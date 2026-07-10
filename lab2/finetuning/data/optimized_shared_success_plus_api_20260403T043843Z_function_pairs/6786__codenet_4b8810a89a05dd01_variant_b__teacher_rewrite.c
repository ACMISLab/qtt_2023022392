/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6786
 * Dataset record id: teacher::codenet_4b8810a89a05dd01_variant_b::grounded_direct_v1
 * sample_id: codenet_4b8810a89a05dd01_variant_b
 * split: val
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
int validate_sorted_matrix_and_neighbor_sum(const int *mat, int rows, int cols, int *out_sum) {
    if (!mat || !out_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = mat + r * cols;
        for (int c = 1; c < cols; ++c) {
            if (row_ptr[c - 1] > row_ptr[c]) {
                return 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r < rows; ++r) {
            if (mat[(r - 1) * cols + c] > mat[r * cols + c]) {
                return 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *p = mat + rr * cols + c0;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += *p;
                    ++p;
                }
            }

            out_sum[r * cols + c] = sum;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int validate_sorted_matrix_and_neighbor_sum(const int *mat, int rows, int cols, int *out_sum) {
    if (!mat || !out_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = mat + r * cols;
        for (int c = 1; c < cols; ++c) {
            if (row_ptr[c - 1] > row_ptr[c]) {
                return 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r < rows; ++r) {
            if (mat[(r - 1) * cols + c] > mat[r * cols + c]) {
                return 0;
            }
        }
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *p = mat + rr * cols + c0;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += *p;
                        ++p;
                    }
                }
                out_sum[r * cols + c] = sum;
            }
        }
        return 1;
    }

    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        int cc0 = (c > 0) ? (c - 1) : c;
        int cc1 = (c + 1 < cols) ? (c + 1) : c;

        const int *p0 = mat + cc0;
        for (int cc = cc0; cc <= cc1; ++cc) {
            sum += *p0;
            ++p0;
        }

        const int *p1 = mat + cols + cc0;
        for (int cc = cc0; cc <= cc1; ++cc) {
            sum += *p1;
            ++p1;
        }

        out_sum[c] = sum;
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        int sum = 0;
        int rr0 = rows - 2;
        int rr1 = rows - 1;
        int cc0 = (c > 0) ? (c - 1) : c;
        int cc1 = (c + 1 < cols) ? (c + 1) : c;
        for (int rr = rr0; rr <= rr1; ++rr) {
            const int *p = mat + rr * cols + cc0;
            for (int cc = cc0; cc <= cc1; ++cc) {
                sum += *p;
                ++p;
            }
        }
        out_sum[r * cols + c] = sum;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int edge = 0; edge < 2; ++edge) {
            int c = edge ? (cols - 1) : 0;
            int sum = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *p = mat + rr * cols + c0;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += *p;
                    ++p;
                }
            }
            out_sum[r * cols + c] = sum;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row_m1 = (const int32_t *)(mat + (r - 1) * cols);
        const int32_t *row_0 = (const int32_t *)(mat + r * cols);
        const int32_t *row_p1 = (const int32_t *)(mat + (r + 1) * cols);
        int32_t *out_row = (int32_t *)(out_sum + r * cols);

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            acc = __riscv_vadd_vv_i32m1(acc, a0, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a1, vl);
            acc = __riscv_vadd_vv_i32m1(acc, a2, vl);
            acc = __riscv_vadd_vv_i32m1(acc, b0, vl);
            acc = __riscv_vadd_vv_i32m1(acc, b1, vl);
            acc = __riscv_vadd_vv_i32m1(acc, b2, vl);
            acc = __riscv_vadd_vv_i32m1(acc, d0, vl);
            acc = __riscv_vadd_vv_i32m1(acc, d1, vl);
            acc = __riscv_vadd_vv_i32m1(acc, d2, vl);

            __riscv_vse32_v_i32m1(out_row + c, acc, vl);
            c += (int)vl;
        }
    }

    return 1;
}
