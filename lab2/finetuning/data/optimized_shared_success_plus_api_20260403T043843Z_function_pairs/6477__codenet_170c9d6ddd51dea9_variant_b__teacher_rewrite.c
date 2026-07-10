/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6477
 * Dataset record id: teacher::codenet_170c9d6ddd51dea9_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_170c9d6ddd51dea9_variant_b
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
int mark_prime_neighborhoods(const int *matrix, int rows, int cols, int stride, int *mask, int mask_stride) {
    if (!matrix || !mask || rows <= 0 || cols <= 0 || stride < cols || mask_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = mask + r * mask_stride;
        for (int c = 0; c < cols; ++c) {
            out_row[c] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int prime_count = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = matrix + (r - 1) * stride;
        const int *row1 = matrix + r * stride;
        const int *row2 = matrix + (r + 1) * stride;
        int *out_row = mask + r * mask_stride;

        for (int c = 1; c < cols - 1; ++c) {
            int sum =
                row0[c - 1] + row0[c] + row0[c + 1] +
                row1[c - 1] + row1[c] + row1[c + 1] +
                row2[c - 1] + row2[c] + row2[c + 1];

            int is_prime = 1;
            if (sum < 2) {
                is_prime = 0;
            } else if (sum > 2 && (sum % 2) == 0) {
                is_prime = 0;
            } else {
                for (int d = 3; d <= sum / d; d += 2) {
                    if ((sum % d) == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            out_row[c] = is_prime;
            prime_count += is_prime;
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_neighborhoods(const int *matrix, int rows, int cols, int stride, int *mask, int mask_stride)
{
    if (!matrix || !mask || rows <= 0 || cols <= 0 || stride < cols || mask_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = mask + r * mask_stride;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_row + c, vz, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int interior = cols - 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
    vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = matrix + (r - 1) * stride;
        const int *row1 = matrix + r * stride;
        const int *row2 = matrix + (r + 1) * stride;
        int *out_row = mask + r * mask_stride;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c - 1, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c - 1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + c - 1, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + c + 1, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

            vbool32_t m_prime = __riscv_vmsge_vx_i32m1_b32(vsum, 2, vl);

            vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vsum, 2, vl);
            vint32m1_t vand1 = __riscv_vand_vx_i32m1(vsum, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
            vbool32_t m_even_gt2 = __riscv_vmand_mm_b32(m_gt2, m_even, vl);
            m_prime =
                __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_even_gt2, vl), vl);

            vbool32_t m_loop = __riscv_vmand_mm_b32(
                m_prime, __riscv_vmsgt_vx_i32m1_b32(vsum, 3, vl), vl);
            for (int d = 3;; d += 2) {
                int dd = d * d;
                vbool32_t m_need = __riscv_vmand_mm_b32(
                    m_loop, __riscv_vmsge_vx_i32m1_b32(vsum, dd, vl), vl);
                if (__riscv_vfirst_m_b32(m_need, vl) < 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vsum, d, vl);
                vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div0, vl);

                vbool32_t m_keep = __riscv_vmnot_m_b32(m_comp, vl);
                m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
                m_loop = __riscv_vmand_mm_b32(m_loop, m_keep, vl);
            }

            vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
            vout = __riscv_vadd_vx_i32m1_m(m_prime, vout, 1, vl);
            __riscv_vse32_v_i32m1(out_row + c, vout, vl);

            vcnt_acc = __riscv_vadd_vx_i32m1_m(m_prime, vcnt_acc, 1, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax));
}
