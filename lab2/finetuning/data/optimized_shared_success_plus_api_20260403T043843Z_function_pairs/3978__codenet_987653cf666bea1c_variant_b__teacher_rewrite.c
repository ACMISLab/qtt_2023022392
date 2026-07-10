/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3978
 * Dataset record id: teacher::codenet_987653cf666bea1c_variant_b::grounded_direct_v1
 * sample_id: codenet_987653cf666bea1c_variant_b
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
int prime_center_neighborhood_sum(const int *matrix, int rows, int cols, int *out) {
    int r, c;
    int prime_count = 0;

    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows * cols; ++r) {
        out[r] = 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (r = 1; r < rows - 1; ++r) {
        const int *row_prev = matrix + (r - 1) * cols;
        const int *row_curr = matrix + r * cols;
        const int *row_next = matrix + (r + 1) * cols;
        int *out_row = out + r * cols;

        for (c = 1; c < cols - 1; ++c) {
            int n = row_curr[c];
            int is_prime = 1;
            int i;

            if (n < 2) {
                is_prime = 0;
            } else if (n == 2) {
                is_prime = 1;
            } else if ((n & 1) == 0) {
                is_prime = 0;
            } else {
                for (i = 3; i <= n / i; i += 2) {
                    if (n % i == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            if (is_prime) {
                int block_sum = 0;
                block_sum += row_prev[c - 1] + row_prev[c] + row_prev[c + 1];
                block_sum += row_curr[c - 1] + row_curr[c] + row_curr[c + 1];
                block_sum += row_next[c - 1] + row_next[c] + row_next[c + 1];
                out_row[c] = block_sum;
                ++prime_count;
            } else {
                out_row[c] = -1;
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_center_neighborhood_sum(const int *matrix, int rows, int cols, int *out)
{
    int r, c;

    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + idx), vz, vl);
            idx += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int inner = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (r = 1; r < rows - 1; ++r) {
        const int *row_prev = matrix + (r - 1) * cols;
        const int *row_curr = matrix + r * cols;
        const int *row_next = matrix + (r + 1) * cols;
        int *out_row = out + r * cols;

        c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner - (c - 1)));

            vint32m1_t rp_l = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c - 1), vl);
            vint32m1_t rp_m = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
            vint32m1_t rp_r = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c + 1), vl);

            vint32m1_t rc_l = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + c - 1), vl);
            vint32m1_t rc_m = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + c), vl);
            vint32m1_t rc_r = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + c + 1), vl);

            vint32m1_t rn_l = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c - 1), vl);
            vint32m1_t rn_m = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
            vint32m1_t rn_r = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(rp_l, rp_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, rp_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, rc_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, rc_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, rc_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, rn_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, rn_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, rn_r, vl);

            vint32m1_t v = rc_m;
            vbool32_t m_valid = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);

            vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
            vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);

            vbool32_t m_valid_even = __riscv_vmand_mm_b32(m_valid, m_even, vl);
            vbool32_t m_composite_even =
                __riscv_vmand_mm_b32(m_valid_even, __riscv_vmnot_m_b32(m_is2, vl), vl);
            vbool32_t m_odd = __riscv_vmand_mm_b32(m_valid, __riscv_vmnot_m_b32(m_even, vl), vl);

            vbool32_t m_composite_odd =
                __riscv_vmseq_vx_i32m1_b32(__riscv_vmv_v_x_i32m1(0, vl), 1, vl);

            for (int d = 3;; d += 2) {
                int d2 = d * d;
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, d2, vl);
                vbool32_t m_active =
                    __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
                vbool32_t m_check = __riscv_vmand_mm_b32(m_active, m_ge, vl);
                if (__riscv_vcpop_m_b32(m_check, vl) == 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, d, vl);
                vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_hit = __riscv_vmand_mm_b32(m_div0, m_check, vl);
                m_composite_odd = __riscv_vmor_mm_b32(m_composite_odd, m_hit, vl);
            }

            vbool32_t m_prime_odd =
                __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
            vbool32_t m_prime = __riscv_vmor_mm_b32(m_is2, m_prime_odd, vl);

            vint32m1_t vout = __riscv_vmv_v_x_i32m1(-1, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, sum, m_prime, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vout, vl);

            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_prime, vl), vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    int prime_count;
    __riscv_vse32_v_i32m1(&prime_count, vred, 1);
    return prime_count;
}
