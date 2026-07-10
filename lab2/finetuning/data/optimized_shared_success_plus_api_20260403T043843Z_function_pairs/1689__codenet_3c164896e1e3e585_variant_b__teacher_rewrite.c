/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1689
 * Dataset record id: teacher::codenet_3c164896e1e3e585_variant_b::grounded_direct_v1
 * sample_id: codenet_3c164896e1e3e585_variant_b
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
void prime_weighted_stencil(const int *matrix, int rows, int cols, unsigned char *prime_cols, int *out) {
    if (!matrix || !prime_cols || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int c = 0; c < cols; ++c) {
        prime_cols[c] = 1;
    }
    prime_cols[0] = 0;
    if (cols > 1) {
        prime_cols[1] = 0;
    }

    for (int p = 2; p <= cols / p; ++p) {
        if (prime_cols[p] == 0) {
            continue;
        }
        int mark = p * p;
        for (; mark < cols; mark += p) {
            prime_cols[mark] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int center = matrix[row_base + c];
            int sum = center;

            if (r > 0) {
                sum += matrix[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                sum += matrix[(r + 1) * cols + c];
            }
            if (c > 0) {
                sum += matrix[row_base + c - 1];
            }
            if (c + 1 < cols) {
                sum += matrix[row_base + c + 1];
            }

            if (prime_cols[c]) {
                sum += center;
            }

            out[row_base + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_stencil(const int *matrix, int rows, int cols, unsigned char *prime_cols, int *out) {
    if (!matrix || !prime_cols || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int c = 0; c < cols; ++c) {
        prime_cols[c] = 1;
    }
    prime_cols[0] = 0;
    if (cols > 1) {
        prime_cols[1] = 0;
    }

    for (int p = 2; p <= cols / p; ++p) {
        if (prime_cols[p] == 0) {
            continue;
        }
        int mark = p * p;
        for (; mark < cols; mark += p) {
            prime_cols[mark] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * cols;
        const int *up_ptr = (r > 0) ? (matrix + (r - 1) * cols) : (const int *)0;
        const int *down_ptr = (r + 1 < rows) ? (matrix + (r + 1) * cols) : (const int *)0;
        int *out_ptr = out + r * cols;

        if (cols == 1) {
            int center = row_ptr[0];
            int sum = center;
            if (up_ptr) {
                sum += up_ptr[0];
            }
            if (down_ptr) {
                sum += down_ptr[0];
            }
            if (prime_cols[0]) {
                sum += center;
            }
            out_ptr[0] = sum;
            continue;
        }

        {
            int center0 = row_ptr[0];
            int sum0 = center0 + row_ptr[1];
            if (up_ptr) {
                sum0 += up_ptr[0];
            }
            if (down_ptr) {
                sum0 += down_ptr[0];
            }
            if (prime_cols[0]) {
                sum0 += center0;
            }
            out_ptr[0] = sum0;
        }

        {
            int last = cols - 1;
            int center_last = row_ptr[last];
            int sum_last = center_last + row_ptr[last - 1];
            if (up_ptr) {
                sum_last += up_ptr[last];
            }
            if (down_ptr) {
                sum_last += down_ptr[last];
            }
            if (prime_cols[last]) {
                sum_last += center_last;
            }
            out_ptr[last] = sum_last;
        }

        int c = 1;
        int interior_end = cols - 1;
        if (c >= interior_end) {
            continue;
        }

        if (rows == 1) {
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                vuint8mf4_t vprime = __riscv_vle8_v_u8mf4(prime_cols + c, vl);
                vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vprime, 0, vl);
                vsum = __riscv_vadd_vv_i32m1_m(mprime, vsum, vcenter, vl);
                __riscv_vse32_v_i32m1(out_ptr + c, vsum, vl);
                c += (int)vl;
            }
            continue;
        }

        if (r == 0) {
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1(down_ptr + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vdown, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                vuint8mf4_t vprime = __riscv_vle8_v_u8mf4(prime_cols + c, vl);
                vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vprime, 0, vl);
                vsum = __riscv_vadd_vv_i32m1_m(mprime, vsum, vcenter, vl);
                __riscv_vse32_v_i32m1(out_ptr + c, vsum, vl);
                c += (int)vl;
            }
            continue;
        }

        if (r + 1 == rows) {
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vup, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                vuint8mf4_t vprime = __riscv_vle8_v_u8mf4(prime_cols + c, vl);
                vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vprime, 0, vl);
                vsum = __riscv_vadd_vv_i32m1_m(mprime, vsum, vcenter, vl);
                __riscv_vse32_v_i32m1(out_ptr + c, vsum, vl);
                c += (int)vl;
            }
            continue;
        }

        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + c, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(down_ptr + c, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vup, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

            vuint8mf4_t vprime = __riscv_vle8_v_u8mf4(prime_cols + c, vl);
            vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vprime, 0, vl);
            vsum = __riscv_vadd_vv_i32m1_m(mprime, vsum, vcenter, vl);
            __riscv_vse32_v_i32m1(out_ptr + c, vsum, vl);
            c += (int)vl;
        }
    }
}
