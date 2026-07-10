/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2923
 * Dataset record id: teacher::codenet_6bddf95e5ec30fb0_variant_b::grounded_direct_v1
 * sample_id: codenet_6bddf95e5ec30fb0_variant_b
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
int mark_prime_cells_with_neighborhood_sum(const int *matrix, int rows, int cols, int max_value,
                                           unsigned char *is_prime, int *prime, int *neighbor_sum) {
    int prime_count = 0;
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    int p = 0;
    for (int i = 2; i <= max_value; ++i) {
        if (is_prime[i]) {
            prime[p++] = i;
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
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
                int row_base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row_base + c;
                    int v = matrix[idx];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        int sum = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = r + dr;
                            if (nr < 0 || nr >= rows) {
                                continue;
                            }
                            int nbase = nr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = c + dc;
                                if (nc < 0 || nc >= cols) {
                                    continue;
                                }
                                sum += matrix[nbase + nc];
                            }
                        }
                        neighbor_sum[idx] = sum;
                        ++prime_count;
                    } else {
                        neighbor_sum[idx] = 0;
                    }
                }
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_cells_with_neighborhood_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *prime, int *neighbor_sum)
{
    int prime_count = 0;
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    {
        int i = 0;
        const int n = max_value + 1;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
            vuint8m1_t vones = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(is_prime + i), vones, vl);
            i += (int)vl;
        }
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    int p = 0;
    for (int i = 2; i <= max_value; ++i) {
        if (is_prime[i]) {
            prime[p++] = i;
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    if (rows >= 3 && cols >= 3) {
        for (int r = 1; r < rows - 1; ++r) {
            const int *row_m1 = matrix + (r - 1) * cols;
            const int *row_0 = matrix + r * cols;
            const int *row_p1 = matrix + (r + 1) * cols;
            int *out_row = neighbor_sum + r * cols;

            int c = 1;
            while (c <= cols - 2) {
                long unsigned int avl = (long unsigned int)(cols - c - 1);
                long unsigned int vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl);

                vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl);
                vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
                vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl);

                vint32m1_t s0 = __riscv_vadd_vv_i32m1(a0, a1, vl);
                s0 = __riscv_vadd_vv_i32m1(s0, a2, vl);

                vint32m1_t s1 = __riscv_vadd_vv_i32m1(b0, b1, vl);
                s1 = __riscv_vadd_vv_i32m1(s1, b2, vl);

                vint32m1_t s2 = __riscv_vadd_vv_i32m1(d0, d1, vl);
                s2 = __riscv_vadd_vv_i32m1(s2, d2, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s2, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), sum, vl);
                c += (int)vl;
            }
        }
    }

    const int interior_enabled = (rows >= 3 && cols >= 3);
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int v = matrix[idx];
            if ((unsigned)v <= (unsigned)max_value && is_prime[v]) {
                int sum;
                if (interior_enabled && r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                    sum = neighbor_sum[idx];
                } else {
                    sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int nbase = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            sum += matrix[nbase + nc];
                        }
                    }
                }
                neighbor_sum[idx] = sum;
                ++prime_count;
            } else {
                neighbor_sum[idx] = 0;
            }
        }
    }

    return prime_count;
}
