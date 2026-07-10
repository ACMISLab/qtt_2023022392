/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4533
 * Dataset record id: teacher::codenet_af086adaf9c83330_variant_b::grounded_direct_v1
 * sample_id: codenet_af086adaf9c83330_variant_b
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
int prime_weighted_neighborhood(const int *src, int rows, int cols, int max_value, unsigned char *prime, int *dst)
{
    if (!src || !prime || !dst || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    if (max_value >= 1) {
        prime[1] = 0;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (prime[i]) {
            for (long long j = (long long)i * 2; j <= max_value; j += i) {
                prime[(int)j] = 0;
            }
        }
    }

    int count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int neighborhood_sum = 0;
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
                    int v = src[rr * cols + cc];
                    if (v >= 0 && v <= max_value && prime[v]) {
                        neighborhood_sum += 1;
                    }
                }
            }
            dst[r * cols + c] = neighborhood_sum;
            if (neighborhood_sum >= 5) {
                count += 1;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_weighted_neighborhood(const int *src, int rows, int cols, int max_value, unsigned char *prime, int *dst)
{
    if (!src || !prime || !dst || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    int prime_len = max_value + 1;
    for (int i = 0; i < prime_len; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(prime_len - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(prime + i, vone, vl);
        i += (int)vl;
    }
    prime[0] = 0;
    if (max_value >= 1) {
        prime[1] = 0;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (prime[i]) {
            for (long long j = (long long)i * 2; j <= max_value; j += i) {
                prime[(int)j] = 0;
            }
        }
    }

    int count = 0;
    if (max_value > 4) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int neighborhood_sum = 0;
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
                        int v = src[rr * cols + cc];
                        if (v >= 0 && v <= max_value && prime[v]) {
                            neighborhood_sum += 1;
                        }
                    }
                }
                dst[r * cols + c] = neighborhood_sum;
                if (neighborhood_sum >= 5) {
                    count += 1;
                }
            }
        }
        return count;
    }

    const int allow3 = (max_value >= 3);
    for (int r = 0; r < rows; ++r) {
        int *out = dst + r * cols;
        if (r == 0 || r == rows - 1 || cols < 3 || rows < 3) {
            for (int c = 0; c < cols; ++c) {
                int neighborhood_sum = 0;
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
                        int v = src[rr * cols + cc];
                        if (v == 2 || (allow3 && v == 3)) {
                            neighborhood_sum += 1;
                        }
                    }
                }
                out[c] = neighborhood_sum;
                if (neighborhood_sum >= 5) {
                    count += 1;
                }
            }
            continue;
        }

        {
            int c = 0;
            int neighborhood_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (rr < 0 || rr >= rows || cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[rr * cols + cc];
                    if (v == 2 || (allow3 && v == 3)) {
                        neighborhood_sum += 1;
                    }
                }
            }
            out[c] = neighborhood_sum;
            if (neighborhood_sum >= 5) {
                count += 1;
            }
        }

        const int *rowm1 = src + (r - 1) * cols;
        const int *row0 = rowm1 + cols;
        const int *rowp1 = row0 + cols;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

            const int *rows_ptr[3] = { rowm1 + c, row0 + c, rowp1 + c };
            for (int rr = 0; rr < 3; ++rr) {
                const int *base = rows_ptr[rr];
                for (int dc = -1; dc <= 1; ++dc) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(base + dc, vl);
                    vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);
                    vbool32_t m = m2;
                    if (allow3) {
                        vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(v, 3, vl);
                        m = __riscv_vmor_mm_b32(m2, m3, vl);
                    }
                    sum = __riscv_vadd_vx_i32m1_m(m, sum, 1, vl);
                }
            }

            __riscv_vse32_v_i32m1(out + c, sum, vl);
            vbool32_t m_ge5 = __riscv_vmsge_vx_i32m1_b32(sum, 5, vl);
            count += (int)__riscv_vcpop_m_b32(m_ge5, vl);

            c += (int)vl;
        }

        {
            int c = cols - 1;
            int neighborhood_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (rr < 0 || rr >= rows || cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[rr * cols + cc];
                    if (v == 2 || (allow3 && v == 3)) {
                        neighborhood_sum += 1;
                    }
                }
            }
            out[c] = neighborhood_sum;
            if (neighborhood_sum >= 5) {
                count += 1;
            }
        }
    }

    return count;
}
