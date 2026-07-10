/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5278
 * Dataset record id: teacher::codenet_d1b0647b9d9a9668_variant_b::grounded_direct_v1
 * sample_id: codenet_d1b0647b9d9a9668_variant_b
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
int count_prime_3x3_sums(const int *mat, unsigned rows, unsigned cols, unsigned stride) {
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int prime_count = 0;

    for (unsigned r = 1; r + 1 < rows; ++r) {
        for (unsigned c = 1; c + 1 < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    unsigned rr = (unsigned)((int)r + dr);
                    unsigned cc = (unsigned)((int)c + dc);
                    sum += mat[rr * stride + cc];
                }
            }

            if (sum < 2) {
                continue;
            }

            int is_prime = 1;
            for (int d = 2; d * d <= sum; ++d) {
                if (sum % d == 0) {
                    is_prime = 0;
                    break;
                }
            }

            if (is_prime) {
                ++prime_count;
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_3x3_sums(const int *mat, unsigned rows, unsigned cols, unsigned stride)
{
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    unsigned inner = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (unsigned r = 1; r + 1 < rows; ++r) {
        const int *row0 = mat + (r - 1) * stride;
        const int *row1 = mat + r * stride;
        const int *row2 = mat + (r + 1) * stride;

        unsigned i = 0;
        while (i < inner) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner - i));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + i, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + i + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + i + 2, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + i, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + i + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + i + 2, vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + i, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + i + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + i + 2, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

            vbool32_t mprime = __riscv_vmsgt_vx_i32m1_b32(vsum, 1, vl);
            for (int d = 2;; ++d) {
                long long dd64 = (long long)d * (long long)d;
                if (dd64 > 2147483647LL) {
                    break;
                }
                int dd = (int)dd64;

                vbool32_t m_ge_dd = __riscv_vmsgt_vx_i32m1_b32(vsum, dd - 1, vl);
                vbool32_t m_check = __riscv_vmand_mm_b32(mprime, m_ge_dd, vl);
                if (__riscv_vfirst_m_b32(m_check, vl) < 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vsum, d, vl);
                vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_kill = __riscv_vmand_mm_b32(m_check, m_div0, vl);
                mprime = __riscv_vmand_mm_b32(mprime, __riscv_vmnot_m_b32(m_kill, vl), vl);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero, vone, mprime, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vincr, vl);

            i += (unsigned)vl;
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
