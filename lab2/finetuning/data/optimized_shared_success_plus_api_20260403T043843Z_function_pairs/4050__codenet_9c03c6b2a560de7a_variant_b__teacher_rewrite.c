/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4050
 * Dataset record id: teacher::codenet_9c03c6b2a560de7a_variant_b::grounded_direct_v1
 * sample_id: codenet_9c03c6b2a560de7a_variant_b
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
int mark_prime_3x3_sums(const int *matrix, int rows, int cols, int stride, unsigned char *mask) {
    if (!matrix || !mask || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int prime_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r * stride + c] = 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            long long sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * stride + (c - 1);
                for (int k = 0; k < 3; ++k) {
                    sum += row_ptr[k];
                }
            }

            int is_prime = 1;
            if (sum < 2) {
                is_prime = 0;
            } else {
                for (long long d = 2; d * d <= sum; ++d) {
                    if (sum % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            mask[r * stride + c] = (unsigned char)is_prime;
            prime_count += is_prime;
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_3x3_sums(const int *matrix, int rows, int cols, int stride, unsigned char *mask)
{
    if (!matrix || !mask || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        unsigned char *mask_row = mask + r * stride;
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(cols - c));
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(mask_row + c, vz, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vcount = vzero;

    for (int r = 1; r < rows - 1; ++r) {
        const int *top = matrix + (r - 1) * stride;
        const int *mid = matrix + r * stride;
        const int *bot = matrix + (r + 1) * stride;
        unsigned char *mask_row = mask + r * stride;

        for (int c = 1; c < cols - 1; c += (int)vl) {
            const unsigned rem = (unsigned)((cols - 1) - c);
            vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

            (void)__riscv_vsetvl_e32m1(vl);
            vint32m1_t t0 = __riscv_vle32_v_i32m1_m(m_valid, top + c - 1, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1_m(m_valid, top + c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1_m(m_valid, top + c + 1, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1_m(m_valid, mid + c - 1, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1_m(m_valid, mid + c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1_m(m_valid, mid + c + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1_m(m_valid, bot + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1_m(m_valid, bot + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1_m(m_valid, bot + c + 1, vl);

            vint64m2_t sum64 = __riscv_vsext_vf2_i64m2(t0, vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(t1, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(t2, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(m0, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(m1, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(m2, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(b0, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(b1, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vsext_vf2_i64m2(b2, vl), vl);

            vbool32_t m_eq2 = __riscv_vmseq_vx_i64m2_b32(sum64, 2, vl);
            vbool32_t m_lt3 = __riscv_vmslt_vx_i64m2_b32(sum64, 3, vl);
            vbool32_t m_ge3 = __riscv_vmnot_m_b32(m_lt3, vl);
            vbool32_t m_odd = __riscv_vmseq_vx_i64m2_b32(__riscv_vand_vx_i64m2(sum64, 1, vl), 1, vl);
            vbool32_t m_candidate = __riscv_vmor_mm_b32(m_eq2, __riscv_vmand_mm_b32(m_ge3, m_odd, vl), vl);
            vbool32_t m_prime = __riscv_vmand_mm_b32(m_candidate, m_valid, vl);
            vbool32_t m_active = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_eq2, vl), vl);

            for (long long d = 3;; d += 2) {
                const long long square = d * d;
                vbool32_t m_need = __riscv_vmand_mm_b32(
                    m_active, __riscv_vmnot_m_b32(__riscv_vmslt_vx_i64m2_b32(sum64, square, vl), vl), vl);

                if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                    break;
                }

                vint64m2_t remv = __riscv_vrem_vx_i64m2_m(m_need, sum64, d, vl);
                vbool32_t m_div = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i64m2_b32(remv, 0, vl), m_need, vl);
                vbool32_t m_keep = __riscv_vmnot_m_b32(m_div, vl);
                m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
                m_active = __riscv_vmand_mm_b32(m_active, m_keep, vl);
            }

            (void)__riscv_vsetvl_e32m1(vl);
            vint32m1_t flags = __riscv_vmerge_vvm_i32m1(vzero, vone, m_prime, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, flags, vl);

            (void)__riscv_vsetvl_e8mf4(vl);
            vuint8mf4_t out = __riscv_vmerge_vvm_u8mf4(
                __riscv_vmv_v_x_u8mf4(0, vl), __riscv_vmv_v_x_u8mf4(1, vl), m_prime, vl);
            __riscv_vse8_v_u8mf4_m(m_valid, mask_row + c, out, vl);
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
