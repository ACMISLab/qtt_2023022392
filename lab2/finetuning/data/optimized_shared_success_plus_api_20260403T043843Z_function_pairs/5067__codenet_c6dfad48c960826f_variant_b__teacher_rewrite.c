/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5067
 * Dataset record id: teacher::codenet_c6dfad48c960826f_variant_b::grounded_direct_v1
 * sample_id: codenet_c6dfad48c960826f_variant_b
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
int count_prime_neighborhood_sums(const int *matrix, int rows, int cols) {
    int count = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += row_ptr[c + dc];
                }
            }

            if (sum < 2) {
                continue;
            }
            if (sum == 2) {
                ++count;
                continue;
            }
            if ((sum & 1) == 0) {
                continue;
            }

            int is_prime = 1;
            for (int d = 3; (long long)d * (long long)d <= (long long)sum; d += 2) {
                if (d != 5 && d % 5 == 0) {
                    continue;
                }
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
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_neighborhood_sums(const int *matrix, int rows, int cols)
{
    int count = 0;
    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = matrix + (r - 1) * cols;
        const int *row1 = matrix + r * cols;
        const int *row2 = matrix + (r + 1) * cols;
        int c = 1;

        while (c < cols - 1) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row0 + c - 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row0 + c, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row0 + c + 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row1 + c - 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row1 + c, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row1 + c + 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row2 + c - 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row2 + c, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(row2 + c + 1, vl), vl);

            vbool32_t m_prime = __riscv_vmsge_vx_i32m1_b32(sumv, 2, vl);

            vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(sumv, 2, vl);
            vint32m1_t vand1 = __riscv_vand_vx_i32m1(sumv, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
            vbool32_t m_even_gt2 = __riscv_vmand_mm_b32(m_gt2, m_even, vl);
            m_prime =
                __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_even_gt2, vl), vl);

            vbool32_t m_loop = __riscv_vmand_mm_b32(
                m_prime, __riscv_vmsgt_vx_i32m1_b32(sumv, 3, vl), vl);
            for (int d = 3;; d += 2) {
                if (d != 5 && (d % 5) == 0) {
                    continue;
                }

                int dd = d * d;
                vbool32_t m_need = __riscv_vmand_mm_b32(
                    m_loop, __riscv_vmsge_vx_i32m1_b32(sumv, dd, vl), vl);
                if (__riscv_vfirst_m_b32(m_need, vl) < 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(sumv, d, vl);
                vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div0, vl);

                vbool32_t m_keep = __riscv_vmnot_m_b32(m_comp, vl);
                m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
                m_loop = __riscv_vmand_mm_b32(m_loop, m_keep, vl);
            }

            count += (int)__riscv_vcpop_m_b32(m_prime, vl);

            c += (int)vl;
        }
    }

    return count;
}
