/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6960
 * Dataset record id: teacher::codenet_930386d199576559_variant_b::grounded_direct_v1
 * sample_id: codenet_930386d199576559_variant_b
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
int count_prime_neighborhood_sums(const int *matrix, int rows, int cols, int radius) {
    if (!matrix || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += matrix[base + cc];
                }
            }

            if (sum >= 2) {
                int is_prime = 1;
                for (int d = 2; (long long)d * d <= sum; ++d) {
                    if (sum % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
                if (is_prime) {
                    ++count;
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_neighborhood_sums(const int *matrix, int rows, int cols, int radius)
{
    if (!matrix || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int width = c1 - c0 + 1;
            size_t vl0 = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

            for (int rr = r0; rr <= r1; ++rr) {
                int idx = rr * cols + c0;
                int remaining = width;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(matrix + idx, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

                    idx += (int)vl;
                    remaining -= (int)vl;
                }
            }

            __riscv_vsetvl_e32m1(vl0);
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl0);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vl0);
            int sum = 0;
            size_t vl1 = __riscv_vsetvl_e32m1(1);
            __riscv_vse32_v_i32m1(&sum, red, vl1);

            if (sum >= 2) {
                int is_prime = 1;
                for (int d = 2; (long long)d * d <= sum; ++d) {
                    if (sum % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
                if (is_prime) {
                    ++count;
                }
            }
        }
    }

    return count;
}
