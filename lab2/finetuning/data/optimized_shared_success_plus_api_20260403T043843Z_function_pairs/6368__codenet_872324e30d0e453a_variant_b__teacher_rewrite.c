/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6368
 * Dataset record id: teacher::codenet_872324e30d0e453a_variant_b::skeleton_first_v1
 * sample_id: codenet_872324e30d0e453a_variant_b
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
int detect_prime_neighborhood_sums(const int *matrix, int rows, int cols, const int *prime_num, int prime_count, unsigned char *flags)
{
    int marked = 0;

    for (int i = 0; i < rows * cols; ++i) {
        flags[i] = 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    sum += matrix[base + dc];
                }
            }

            if (sum < 2) {
                continue;
            }

            int is_prime = 1;
            for (int i = 0; i < prime_count; ++i) {
                int p = prime_num[i];
                if ((long long)p * (long long)p > (long long)sum) {
                    break;
                }
                if (sum % p == 0) {
                    is_prime = 0;
                    break;
                }
            }

            flags[r * cols + c] = (unsigned char)is_prime;
            marked += is_prime;
        }
    }

    return marked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_prime_neighborhood_sums(const int *matrix, int rows, int cols, const int *prime_num, int prime_count, unsigned char *flags)
{
    int marked = 0;

    for (int i = 0; i < rows * cols; ++i) {
        flags[i] = 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row_m1_base = (const int32_t *)&matrix[(r - 1) * cols];
        const int32_t *row_0_base = (const int32_t *)&matrix[r * cols];
        const int32_t *row_p1_base = (const int32_t *)&matrix[(r + 1) * cols];
        unsigned char *flags_row = flags + r * cols;

        int c = 1;
        const int c_end = cols - 1;
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

            const int32_t *row_m1 = row_m1_base + (c - 1);
            const int32_t *row_0 = row_0_base + (c - 1);
            const int32_t *row_p1 = row_p1_base + (c - 1);

            vint32m1_t sum = __riscv_vle32_v_i32m1(row_m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_m1 + 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_m1 + 2, vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_0, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_0 + 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_0 + 2, vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_p1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_p1 + 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(row_p1 + 2, vl), vl);

            vbool32_t m_prime = __riscv_vmsge_vx_i32m1_b32(sum, 2, vl);
            vbool32_t m_check = m_prime;

            for (int pi = 0; pi < prime_count; ++pi) {
                const int p = prime_num[pi];
                const long long p2ll = (long long)p * (long long)p;
                if (p2ll > 2147483647LL) {
                    break;
                }
                const int p2 = (int)p2ll;

                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(sum, p2, vl);
                vbool32_t m_do = __riscv_vmand_mm_b32(m_check, m_ge, vl);

                vint32m1_t rem = __riscv_vrem_vx_i32m1(sum, p, vl);
                vbool32_t m_eq0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                vbool32_t m_div = __riscv_vmand_mm_b32(m_do, m_eq0, vl);
                vbool32_t m_not_div = __riscv_vmnot_m_b32(m_div, vl);

                m_prime = __riscv_vmand_mm_b32(m_prime, m_not_div, vl);
                m_check = __riscv_vmand_mm_b32(m_do, m_not_div, vl);

                if (__riscv_vcpop_m_b32(m_check, vl) == 0) {
                    break;
                }
            }

            vuint8mf4_t ones = __riscv_vmv_v_x_u8mf4(1, vl);
            __riscv_vse8_v_u8mf4_m(m_prime, flags_row + c, ones, vl);
            marked += (int)__riscv_vcpop_m_b32(m_prime, vl);

            c += (int)vl;
        }
    }

    return marked;
}
