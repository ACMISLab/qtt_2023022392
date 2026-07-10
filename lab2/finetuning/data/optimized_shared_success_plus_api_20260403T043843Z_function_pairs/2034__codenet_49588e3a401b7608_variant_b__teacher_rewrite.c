/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2034
 * Dataset record id: teacher::codenet_49588e3a401b7608_variant_b::grounded_direct_v1
 * sample_id: codenet_49588e3a401b7608_variant_b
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
int compute_prime_neighborhood_mask(const int *matrix, int rows, int cols,
                                    const unsigned short *divisors, int divisor_count,
                                    unsigned char *mask) {
    if (!matrix || !divisors || !mask || rows <= 0 || cols <= 0 || divisor_count <= 0) {
        return 0;
    }

    int prime_cells = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;

            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                mask[idx] = 0;
                continue;
            }

            int neighborhood_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    neighborhood_sum += matrix[base + (c + dc)];
                }
            }

            int is_prime = (neighborhood_sum > 1);
            if (is_prime) {
                for (int k = 0; k < divisor_count; ++k) {
                    unsigned int d = divisors[k];
                    if (d < 2) {
                        continue;
                    }
                    if ((unsigned long long)d * (unsigned long long)d > (unsigned long long)neighborhood_sum) {
                        break;
                    }
                    if (neighborhood_sum % (int)d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            mask[idx] = (unsigned char)is_prime;
            prime_cells += is_prime;
        }
    }

    return prime_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_prime_neighborhood_mask(const int *matrix, int rows, int cols, const unsigned short *divisors, int divisor_count, unsigned char *mask)
{
    if (!matrix || !divisors || !mask || rows <= 0 || cols <= 0 || divisor_count <= 0) {
        return 0;
    }

    int total_cells = rows * cols;
    for (int i = 0; i < total_cells; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total_cells - i));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0u, vl);
        __riscv_vse8_v_u8m1(mask + i, vzero, vl);
        i += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int interior_cols = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m4((size_t)interior_cols);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_above = matrix + (r - 1) * cols;
        const int *row_mid = matrix + r * cols;
        const int *row_below = matrix + (r + 1) * cols;
        int row_base = r * cols;

        int processed = 0;
        while (processed < interior_cols) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(interior_cols - processed));
            int c = 1 + processed;

            vint32m4_t vsum = __riscv_vmv_v_x_i32m4(0, vl);

            vint32m4_t v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_above + c - 1), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);
            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_above + c), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);
            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_above + c + 1), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);

            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_mid + c - 1), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);
            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_mid + c), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);
            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_mid + c + 1), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);

            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_below + c - 1), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);
            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_below + c), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);
            v0 = __riscv_vle32_v_i32m4((const int32_t *)(row_below + c + 1), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v0, vl);

            vbool8_t m_prime = __riscv_vmsgt_vx_i32m4_b8(vsum, 1, vl);
            vuint32m4_t vsum_u = __riscv_vreinterpret_v_i32m4_u32m4(vsum);

            for (int k = 0; k < divisor_count; ++k) {
                unsigned int d = divisors[k];
                if (d < 2u) {
                    continue;
                }

                unsigned int dd = d * d;
                vbool8_t m_ge = __riscv_vmsgeu_vx_u32m4_b8(vsum_u, dd, vl);
                vbool8_t m_need = __riscv_vmand_mm_b8(m_prime, m_ge, vl);

                vuint32m4_t vrem = __riscv_vremu_vx_u32m4(vsum_u, d, vl);
                vbool8_t m_div0 = __riscv_vmseq_vx_u32m4_b8(vrem, 0u, vl);
                vbool8_t m_comp = __riscv_vmand_mm_b8(m_need, m_div0, vl);

                vbool8_t m_notcomp = __riscv_vmnot_m_b8(m_comp, vl);
                m_prime = __riscv_vmand_mm_b8(m_prime, m_notcomp, vl);
            }

            vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0u, vl);
            vuint8m1_t vout = __riscv_vmerge_vxm_u8m1(vzero8, 1u, m_prime, vl);
            __riscv_vse8_v_u8m1(mask + row_base + c, vout, vl);

            vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t vone32 = __riscv_vmv_v_x_i32m4(1, vl);
            vint32m4_t vcnt = __riscv_vmerge_vvm_i32m4(vzero32, vone32, m_prime, vl);
            vacc = __riscv_vadd_vv_i32m4(vacc, vcnt, vl);

            processed += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vsum, 1);
    return (int)tmp[0];
}
