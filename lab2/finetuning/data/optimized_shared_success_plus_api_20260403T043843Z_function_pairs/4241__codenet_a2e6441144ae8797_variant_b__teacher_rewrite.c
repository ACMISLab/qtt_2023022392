/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4241
 * Dataset record id: teacher::codenet_a2e6441144ae8797_variant_b::grounded_direct_v1
 * sample_id: codenet_a2e6441144ae8797_variant_b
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
int factor_to_neighborhood_matrix(const unsigned long long *values, int n,
                                  int rows, int cols,
                                  unsigned int matrix[rows][cols],
                                  unsigned int neighborhood[rows][cols]) {
    if (values == 0 || matrix == 0 || neighborhood == 0 || n <= 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            matrix[r][c] = 0U;
            neighborhood[r][c] = 0U;
        }
    }

    int total_factors = 0;
    for (int idx = 0; idx < n; ++idx) {
        unsigned long long x = values[idx];
        if (x < 2ULL) {
            continue;
        }

        for (unsigned long long d = 2ULL; d <= x / d; ++d) {
            while (x % d == 0ULL) {
                int r = (int)(d % (unsigned long long)rows);
                int c = idx % cols;
                matrix[r][c] += 1U;
                x /= d;
                ++total_factors;
            }
        }

        if (x > 1ULL) {
            int r = (int)(x % (unsigned long long)rows);
            int c = idx % cols;
            matrix[r][c] += 1U;
            ++total_factors;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            unsigned int acc = 0U;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += matrix[rr][cc];
                }
            }
            neighborhood[r][c] = acc;
        }
    }

    return total_factors;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int factor_to_neighborhood_matrix(const unsigned long long *values, int n, int rows, int cols, unsigned int matrix[rows][cols], unsigned int neighborhood[rows][cols])
{
    if (values == 0 || matrix == 0 || neighborhood == 0 || n <= 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    uint32_t *m_flat = (uint32_t *)(void *)&matrix[0][0];
    uint32_t *nb_flat = (uint32_t *)(void *)&neighborhood[0][0];
    const size_t total = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vuint32m1_t vz = __riscv_vmv_v_x_u32m1(0u, vl);
        __riscv_vse32_v_u32m1(m_flat + i, vz, vl);
        __riscv_vse32_v_u32m1(nb_flat + i, vz, vl);
        i += vl;
    }

    int total_factors = 0;
    const unsigned long long rows_ull = (unsigned long long)rows;
    for (int idx = 0; idx < n; ++idx) {
        unsigned long long x = values[idx];
        if (x < 2ULL) {
            continue;
        }
        const int c = idx % cols;

        for (unsigned long long d = 2ULL; d <= x / d; ++d) {
            while (x % d == 0ULL) {
                int r = (int)(d % rows_ull);
                matrix[r][c] += 1U;
                x /= d;
                ++total_factors;
            }
        }

        if (x > 1ULL) {
            int r = (int)(x % rows_ull);
            matrix[r][c] += 1U;
            ++total_factors;
        }
    }

    if (rows >= 3 && cols >= 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (r > 0 && (r + 1) < rows && c > 0 && (c + 1) < cols) {
                    continue;
                }
                unsigned int acc = 0U;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        acc += matrix[rr][cc];
                    }
                }
                neighborhood[r][c] = acc;
            }
        }

        for (int r = 1; (r + 1) < rows; ++r) {
            const uint32_t *rowm1 = (const uint32_t *)(const void *)&matrix[r - 1][0];
            const uint32_t *row0 = (const uint32_t *)(const void *)&matrix[r][0];
            const uint32_t *rowp1 = (const uint32_t *)(const void *)&matrix[r + 1][0];
            uint32_t *out = (uint32_t *)(void *)&neighborhood[r][0];

            const int limit = cols - 1;
            for (int c = 1; c < limit;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));

                vuint32m1_t s0 = __riscv_vle32_v_u32m1(rowm1 + (c - 1), vl);
                vuint32m1_t s1 = __riscv_vle32_v_u32m1(rowm1 + c, vl);
                vuint32m1_t s2 = __riscv_vle32_v_u32m1(rowm1 + (c + 1), vl);
                vuint32m1_t sum = __riscv_vadd_vv_u32m1(__riscv_vadd_vv_u32m1(s0, s1, vl), s2, vl);

                s0 = __riscv_vle32_v_u32m1(row0 + (c - 1), vl);
                s1 = __riscv_vle32_v_u32m1(row0 + c, vl);
                s2 = __riscv_vle32_v_u32m1(row0 + (c + 1), vl);
                sum = __riscv_vadd_vv_u32m1(sum, __riscv_vadd_vv_u32m1(__riscv_vadd_vv_u32m1(s0, s1, vl), s2, vl), vl);

                s0 = __riscv_vle32_v_u32m1(rowp1 + (c - 1), vl);
                s1 = __riscv_vle32_v_u32m1(rowp1 + c, vl);
                s2 = __riscv_vle32_v_u32m1(rowp1 + (c + 1), vl);
                sum = __riscv_vadd_vv_u32m1(sum, __riscv_vadd_vv_u32m1(__riscv_vadd_vv_u32m1(s0, s1, vl), s2, vl), vl);

                __riscv_vse32_v_u32m1(out + c, sum, vl);
                c += (int)vl;
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                unsigned int acc = 0U;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        acc += matrix[rr][cc];
                    }
                }
                neighborhood[r][c] = acc;
            }
        }
    }

    return total_factors;
}
