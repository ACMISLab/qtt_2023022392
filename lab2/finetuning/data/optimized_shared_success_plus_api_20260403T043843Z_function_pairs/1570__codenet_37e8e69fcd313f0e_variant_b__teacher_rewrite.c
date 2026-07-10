/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1570
 * Dataset record id: teacher::codenet_37e8e69fcd313f0e_variant_b::grounded_direct_v1
 * sample_id: codenet_37e8e69fcd313f0e_variant_b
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
int count_prime_3x3_sums(const int *mat, int rows, int cols, int stride) {
    if (!mat || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int prime_windows = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = mat + (r + dr) * stride + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    sum += row_ptr[dc];
                }
            }

            if (sum == 2) {
                prime_windows += 1;
            } else if (sum > 2 && (sum % 2 != 0)) {
                int is_prime = 1;
                for (int d = 3; d * d <= sum; d += 2) {
                    if (sum % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
                prime_windows += is_prime;
            }
        }
    }

    return prime_windows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_3x3_sums(const int *mat, int rows, int cols, int stride)
{
    if (!mat || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    ptrdiff_t row_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int rcount = rows - 2; /* center rows: 1 .. rows-2 */
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int c = 1; c < cols - 1; ++c) {
        int i = 0;
        while (i < rcount) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rcount - i));
            int r = 1 + i;

            const int32_t *p00 = (const int32_t *)(mat + (r - 1) * stride + (c - 1));
            const int32_t *p01 = p00 + 1;
            const int32_t *p02 = p00 + 2;

            const int32_t *p10 = (const int32_t *)(mat + (r + 0) * stride + (c - 1));
            const int32_t *p11 = p10 + 1;
            const int32_t *p12 = p10 + 2;

            const int32_t *p20 = (const int32_t *)(mat + (r + 1) * stride + (c - 1));
            const int32_t *p21 = p20 + 1;
            const int32_t *p22 = p20 + 2;

            vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p00, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p01, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p02, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p10, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p11, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p12, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p20, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p21, row_byte_stride, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vlse32_v_i32m1(p22, row_byte_stride, vl), vl);

            vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(sumv, 2, vl);
            vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(sumv, 2, vl);
            vint32m1_t v_and1 = __riscv_vand_vx_i32m1(sumv, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);
            vbool32_t m_cand = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
            vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(sumv, vinit, vl);
            int max_sum = (int)__riscv_vmv_x_s_i32m1_i32(vmax);
            if (max_sum >= 9) {
                for (int d = 3; (int64_t)d * (int64_t)d <= (int64_t)max_sum; d += 2) {
                    int d2 = d * d;
                    vbool32_t m_d2 = __riscv_vmsge_vx_i32m1_b32(sumv, d2, vl);
                    vbool32_t m_active = __riscv_vmand_mm_b32(m_cand, m_d2, vl);

                    vint32m1_t rem = __riscv_vrem_vx_i32m1(sumv, d, vl);
                    vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                    vbool32_t m_comp = __riscv_vmand_mm_b32(m_active, m_div0, vl);

                    vbool32_t m_not_comp = __riscv_vmnot_m_b32(m_comp, vl);
                    m_cand = __riscv_vmand_mm_b32(m_cand, m_not_comp, vl);
                }
            }

            vbool32_t m_prime = __riscv_vmor_mm_b32(m_eq2, m_cand, vl);
            vcount = __riscv_vadd_vx_i32m1_m(m_prime, vcount, 1, vl);

            i += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
