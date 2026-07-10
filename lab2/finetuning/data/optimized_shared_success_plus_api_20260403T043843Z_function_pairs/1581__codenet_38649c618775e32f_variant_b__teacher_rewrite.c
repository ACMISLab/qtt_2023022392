/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1581
 * Dataset record id: teacher::codenet_38649c618775e32f_variant_b::grounded_direct_v1
 * sample_id: codenet_38649c618775e32f_variant_b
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
int prime_radius_stencil_2d(const int *input, int rows, int cols, int max_radius,
                            int *prime_flags, int *prime_values, int *output) {
    if (!input || !prime_flags || !prime_values || !output || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (max_radius < 2) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            for (int c = 0; c < cols; ++c) {
                output[base + c] = input[base + c];
            }
        }
        return 0;
    }

    for (int i = 0; i <= max_radius; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    prime_flags[1] = 0;

    int prime_count = 0;
    for (int i = 2; i <= max_radius; ++i) {
        if (prime_flags[i]) {
            prime_values[prime_count++] = i;
            for (int j = i + i; j <= max_radius; j += i) {
                prime_flags[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int acc = input[row_base + c];
            for (int k = 0; k < prime_count; ++k) {
                int d = prime_values[k];
                int rr = r - d;
                int cc = c - d;

                if (rr >= 0) {
                    acc += input[rr * cols + c];
                }
                rr = r + d;
                if (rr < rows) {
                    acc += input[rr * cols + c];
                }
                if (cc >= 0) {
                    acc += input[row_base + cc];
                }
                cc = c + d;
                if (cc < cols) {
                    acc += input[row_base + cc];
                }
            }
            output[row_base + c] = acc;
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_radius_stencil_2d(const int *input, int rows, int cols, int max_radius, int *prime_flags, int *prime_values, int *output)
{
    if (!input || !prime_flags || !prime_values || !output || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (max_radius < 2) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + base + c), vl);
                __riscv_vse32_v_i32m1((int32_t *)(output + base + c), v, vl);
                c += (int)vl;
            }
        }
        return 0;
    }

    for (int i = 0; i <= max_radius; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_radius + 1 - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime_flags + i), ones, vl);
        i += (int)vl;
    }
    prime_flags[0] = 0;
    prime_flags[1] = 0;

    int prime_count = 0;
    for (int i = 2; i <= max_radius; ++i) {
        if (prime_flags[i]) {
            prime_values[prime_count++] = i;
            for (int j = i + i; j <= max_radius; j += i) {
                prime_flags[j] = 0;
            }
        }
    }

    int max_prime = prime_values[prime_count - 1];
    int c_start = max_prime;
    int c_end = cols - max_prime;
    if (c_start < 0) c_start = 0;
    if (c_end < 0) c_end = 0;
    if (c_start > cols) c_start = cols;
    if (c_end > cols) c_end = cols;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (int c = 0; c < c_start; ++c) {
            int acc = input[row_base + c];
            for (int k = 0; k < prime_count; ++k) {
                int d = prime_values[k];
                int rr = r - d;
                int cc = c - d;

                if (rr >= 0) acc += input[rr * cols + c];
                rr = r + d;
                if (rr < rows) acc += input[rr * cols + c];
                if (cc >= 0) acc += input[row_base + cc];
                cc = c + d;
                if (cc < cols) acc += input[row_base + cc];
            }
            output[row_base + c] = acc;
        }

        if (c_start < c_end) {
            int c = c_start;
            while (c < c_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(input + row_base + c), vl);

                for (int k = 0; k < prime_count; ++k) {
                    int d = prime_values[k];

                    int rr0 = r - d;
                    if (rr0 >= 0) {
                        int base0 = rr0 * cols;
                        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(input + base0 + c), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v0, vl);
                    }

                    int rr1 = r + d;
                    if (rr1 < rows) {
                        int base1 = rr1 * cols;
                        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(input + base1 + c), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v1, vl);
                    }

                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(input + row_base + (c - d)), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vlft, vl);

                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(input + row_base + (c + d)), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vrgt, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(output + row_base + c), vacc, vl);
                c += (int)vl;
            }
        }

        for (int c = c_end; c < cols; ++c) {
            int acc = input[row_base + c];
            for (int k = 0; k < prime_count; ++k) {
                int d = prime_values[k];
                int rr = r - d;
                int cc = c - d;

                if (rr >= 0) acc += input[rr * cols + c];
                rr = r + d;
                if (rr < rows) acc += input[rr * cols + c];
                if (cc >= 0) acc += input[row_base + cc];
                cc = c + d;
                if (cc < cols) acc += input[row_base + cc];
            }
            output[row_base + c] = acc;
        }
    }

    return prime_count;
}
