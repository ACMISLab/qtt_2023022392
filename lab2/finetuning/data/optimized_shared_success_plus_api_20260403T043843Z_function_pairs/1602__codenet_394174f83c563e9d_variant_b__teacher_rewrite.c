/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1602
 * Dataset record id: teacher::codenet_394174f83c563e9d_variant_b::grounded_direct_v1
 * sample_id: codenet_394174f83c563e9d_variant_b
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
void build_prime_neighborhood_map(const int *matrix, int rows, int cols, int radius, int max_value, unsigned char *is_prime, int *out_map) {
    if (!matrix || !is_prime || !out_map || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    if (max_value >= 0) {
        for (int i = 0; i <= max_value; ++i) {
            is_prime[i] = 1;
        }
        is_prime[0] = 0;
        if (max_value >= 1) {
            is_prime[1] = 0;
        }

        for (int p = 2; (long long)p * (long long)p <= max_value; ++p) {
            if (is_prime[p]) {
                for (int multiple = p * p; multiple <= max_value; multiple += p) {
                    is_prime[multiple] = 0;
                }
            }
        }
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int r0 = r - radius;
                    int r1 = r + radius;
                    int c0 = c - radius;
                    int c1 = c + radius;
                    int acc = 0;

                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    for (int nr = r0; nr <= r1; ++nr) {
                        const int *row_ptr = matrix + nr * cols;
                        for (int nc = c0; nc <= c1; ++nc) {
                            int v = row_ptr[nc];
                            if (v >= 2 && v <= max_value && is_prime[v]) {
                                acc += v;
                            }
                        }
                    }

                    out_map[r * cols + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighborhood_map(const int *matrix, int rows, int cols, int radius, int max_value, unsigned char *is_prime, int *out_map)
{
    if (!matrix || !is_prime || !out_map || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    if (max_value >= 0) {
        for (int i = 0; i <= max_value; ++i) {
            is_prime[i] = 1;
        }
        is_prime[0] = 0;
        if (max_value >= 1) {
            is_prime[1] = 0;
        }

        for (int p = 2; (long long)p * (long long)p <= (long long)max_value; ++p) {
            if (is_prime[p]) {
                for (int multiple = p * p; multiple <= max_value; multiple += p) {
                    is_prime[multiple] = 0;
                }
            }
        }
    }

    {
void *malloc(size_t);
void free(void *);

        size_t total = (size_t)rows * (size_t)cols;
        if (rows != 0 && total / (size_t)rows != (size_t)cols) {
            return;
        }
        if (total > ((size_t)-1) / sizeof(int)) {
            return;
        }

        int *prime_matrix = (int *)malloc(total * sizeof(int));
        if (!prime_matrix) {
            for (int br = 0; br < rows; br += 4) {
                int r_end = br + 4;
                if (r_end > rows) r_end = rows;

                for (int bc = 0; bc < cols; bc += 4) {
                    int c_end = bc + 4;
                    if (c_end > cols) c_end = cols;

                    for (int r = br; r < r_end; ++r) {
                        for (int c = bc; c < c_end; ++c) {
                            int r0 = r - radius;
                            int r1 = r + radius;
                            int c0 = c - radius;
                            int c1 = c + radius;
                            int acc = 0;

                            if (r0 < 0) r0 = 0;
                            if (c0 < 0) c0 = 0;
                            if (r1 >= rows) r1 = rows - 1;
                            if (c1 >= cols) c1 = cols - 1;

                            for (int nr = r0; nr <= r1; ++nr) {
                                const int *row_ptr = matrix + nr * cols;
                                for (int nc = c0; nc <= c1; ++nc) {
                                    int v = row_ptr[nc];
                                    if (v >= 2 && v <= max_value && is_prime[v]) {
                                        acc += v;
                                    }
                                }
                            }

                            out_map[r * cols + c] = acc;
                        }
                    }
                }
            }
            return;
        }

        for (int r = 0; r < rows; ++r) {
            const int *row_ptr = matrix + (size_t)r * (size_t)cols;
            int *dst_ptr = prime_matrix + (size_t)r * (size_t)cols;
            for (int c = 0; c < cols; ++c) {
                int v = row_ptr[c];
                int pv = 0;
                if (v >= 2 && v <= max_value && is_prime[v]) {
                    pv = v;
                }
                dst_ptr[c] = pv;
            }
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int br = 0; br < rows; br += 4) {
            int r_end = br + 4;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += 4) {
                int c_end = bc + 4;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        int r0 = r - radius;
                        int r1 = r + radius;
                        int c0 = c - radius;
                        int c1 = c + radius;
                        int acc = 0;

                        if (r0 < 0) r0 = 0;
                        if (c0 < 0) c0 = 0;
                        if (r1 >= rows) r1 = rows - 1;
                        if (c1 >= cols) c1 = cols - 1;

                        for (int nr = r0; nr <= r1; ++nr) {
                            const int *row_ptr = prime_matrix + (size_t)nr * (size_t)cols;

                            int nc = c0;
                            vint32m1_t vacc = vzero;
                            while (nc <= c1) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - nc + 1));
                                vint32m1_t vdata =
                                    __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + nc), vl);
                                vacc = __riscv_vadd_vv_i32m1(vacc, vdata, vl);
                                nc += (int)vl;
                            }

                            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                            int32_t partial = 0;
                            __riscv_vse32_v_i32m1(&partial, vred, 1);
                            acc += (int)partial;
                        }

                        out_map[r * cols + c] = acc;
                    }
                }
            }
        }

        free(prime_matrix);
    }
}
