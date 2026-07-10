/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4352
 * Dataset record id: teacher::codenet_a7513db7396b19c4_variant_b::grounded_direct_v1
 * sample_id: codenet_a7513db7396b19c4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int neighborhood_falling_product_mod(const int *input, int rows, int cols, int radius, int r, int p, int *output)
{
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 0 || r < 0 || p <= 0) {
        return -1;
    }

    for (int bi = 0; bi < rows; bi += 2) {
        int i_end = bi + 2;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += 2) {
            int j_end = bj + 2;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    long long n = 0;

                    for (int di = -radius; di <= radius; ++di) {
                        int rr = i + di;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dj = -radius; dj <= radius; ++dj) {
                            int cc = j + dj;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            int v = input[rr * cols + cc];
                            n += (v >= 0) ? (long long)v : (long long)(-v);
                        }
                    }

                    if (n < (long long)r) {
                        output[i * cols + j] = 0;
                        continue;
                    }

                    long long result = 1 % p;
                    for (int k = 0; k < r; ++k) {
                        long long term = (n - k) % p;
                        result = (result * term) % p;
                    }

                    output[i * cols + j] = (int)result;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_falling_product_mod(const int *input, int rows, int cols, int radius, int r, int p, int *output)
{
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 0 || r < 0 || p <= 0) {
        return -1;
    }

    for (int bi = 0; bi < rows; bi += 2) {
        int i_end = bi + 2;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += 2) {
            int j_end = bj + 2;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int c0 = j - radius;
                    if (c0 < 0) {
                        c0 = 0;
                    }
                    int c1 = j + radius;
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }
                    int span = c1 - c0 + 1;

                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                    for (int di = -radius; di <= radius; ++di) {
                        int rr = i + di;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const int *row_ptr = input + rr * cols + c0;
                        int processed = 0;
                        while (processed < span) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(span - processed));

                            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + processed, vl);
                            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(v, 0, vl);
                            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, neg, vl);

                            vint64m2_t vabs64 = __riscv_vsext_vf2_i64m2(vabs, vl);
                            vacc = __riscv_vadd_vv_i64m2(vacc, vabs64, vl);

                            processed += (int)vl;
                        }
                    }

                    vint64m1_t red =
                        __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
                    long long n = __riscv_vmv_x_s_i64m1_i64(red);

                    if (n < (long long)r) {
                        output[i * cols + j] = 0;
                        continue;
                    }

                    long long result = 1 % p;
                    for (int k = 0; k < r; ++k) {
                        long long term = (n - k) % p;
                        result = (result * term) % p;
                    }

                    output[i * cols + j] = (int)result;
                }
            }
        }
    }

    return 0;
}
