/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3937
 * Dataset record id: teacher::codenet_968c7f5bbe257ac0_variant_b::grounded_direct_v1
 * sample_id: codenet_968c7f5bbe257ac0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int neighborhood_factorized_score(const int *src, int rows, int cols, int src_stride,
                                  int *dst, int dst_stride) {
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int processed = 0;
    int block_r = 1;
    while (block_r < rows - 1) {
        int block_c = 1;
        int r_stop = block_r + 2;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        while (block_c < cols - 1) {
            int c_stop = block_c + 2;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            int r = block_r;
            while (r < r_stop) {
                int c = block_c;
                while (c < c_stop) {
                    int score = 0;
                    int dr = -1;
                    while (dr <= 1) {
                        int dc = -1;
                        while (dc <= 1) {
                            int v = src[(r + dr) * src_stride + (c + dc)];
                            unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;

                            if (mag > 0U) {
                                unsigned int d = mag - 1U;
                                unsigned int r2 = 0U;
                                while (d != 0U && (d % 2U) == 0U) {
                                    d /= 2U;
                                    r2++;
                                }
                                score += (int)d;
                                score -= (int)r2;
                            }

                            dc++;
                        }
                        dr++;
                    }

                    dst[r * dst_stride + c] = score;
                    processed++;
                    c++;
                }
                r++;
            }

            block_c += 2;
        }

        block_r += 2;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_factorized_score(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int processed = 0;

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int32_t *p_tl = (const int32_t *)(src + (r - 1) * src_stride + (c - 1));
            const int32_t *p_tc = (const int32_t *)(src + (r - 1) * src_stride + c);
            const int32_t *p_tr = (const int32_t *)(src + (r - 1) * src_stride + (c + 1));
            const int32_t *p_ml = (const int32_t *)(src + r * src_stride + (c - 1));
            const int32_t *p_mc = (const int32_t *)(src + r * src_stride + c);
            const int32_t *p_mr = (const int32_t *)(src + r * src_stride + (c + 1));
            const int32_t *p_bl = (const int32_t *)(src + (r + 1) * src_stride + (c - 1));
            const int32_t *p_bc = (const int32_t *)(src + (r + 1) * src_stride + c);
            const int32_t *p_br = (const int32_t *)(src + (r + 1) * src_stride + (c + 1));

            vuint32m1_t v_tl = __riscv_vle32_v_u32m1((const uint32_t *)p_tl, vl);
            vuint32m1_t v_tc = __riscv_vle32_v_u32m1((const uint32_t *)p_tc, vl);
            vuint32m1_t v_tr = __riscv_vle32_v_u32m1((const uint32_t *)p_tr, vl);
            vuint32m1_t v_ml = __riscv_vle32_v_u32m1((const uint32_t *)p_ml, vl);
            vuint32m1_t v_mc = __riscv_vle32_v_u32m1((const uint32_t *)p_mc, vl);
            vuint32m1_t v_mr = __riscv_vle32_v_u32m1((const uint32_t *)p_mr, vl);
            vuint32m1_t v_bl = __riscv_vle32_v_u32m1((const uint32_t *)p_bl, vl);
            vuint32m1_t v_bc = __riscv_vle32_v_u32m1((const uint32_t *)p_bc, vl);
            vuint32m1_t v_br = __riscv_vle32_v_u32m1((const uint32_t *)p_br, vl);

            vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0U, vl);
            vuint32m1_t vscore = __riscv_vmv_v_x_u32m1(0U, vl);

            for (int n = 0; n < 9; ++n) {
                vuint32m1_t v = (n == 0) ? v_tl
                               : (n == 1) ? v_tc
                               : (n == 2) ? v_tr
                               : (n == 3) ? v_ml
                               : (n == 4) ? v_mc
                               : (n == 5) ? v_mr
                               : (n == 6) ? v_bl
                               : (n == 7) ? v_bc
                                        : v_br;

                vbool32_t m_neg = __riscv_vmsgtu_vx_u32m1_b32(v, 0x7FFFFFFFU, vl);
                vuint32m1_t vneg = __riscv_vsub_vv_u32m1(vzero_u32, v, vl);
                vuint32m1_t mag = __riscv_vmerge_vvm_u32m1(v, vneg, m_neg, vl);

                vbool32_t m_mag0 = __riscv_vmseq_vx_u32m1_b32(mag, 0U, vl);
                vuint32m1_t d = __riscv_vsub_vx_u32m1(mag, 1U, vl);
                d = __riscv_vmerge_vxm_u32m1(d, 0U, m_mag0, vl);

                vuint32m1_t r2 = __riscv_vmv_v_x_u32m1(0U, vl);
                while (1) {
                    vbool32_t m_d_nz = __riscv_vmsgtu_vx_u32m1_b32(d, 0U, vl);
                    vuint32m1_t d_and1 = __riscv_vand_vx_u32m1(d, 1U, vl);
                    vbool32_t m_lsb0 = __riscv_vmseq_vx_u32m1_b32(d_and1, 0U, vl);
                    vbool32_t m_even = __riscv_vmand_mm_b32(m_d_nz, m_lsb0, vl);

                    if (__riscv_vcpop_m_b32(m_even, vl) == 0) {
                        break;
                    }

                    vuint32m1_t d_shift = __riscv_vsrl_vx_u32m1(d, 1U, vl);
                    d = __riscv_vmerge_vvm_u32m1(d, d_shift, m_even, vl);
                    vuint32m1_t r2_inc = __riscv_vadd_vx_u32m1(r2, 1U, vl);
                    r2 = __riscv_vmerge_vvm_u32m1(r2, r2_inc, m_even, vl);
                }

                vuint32m1_t contrib = __riscv_vsub_vv_u32m1(d, r2, vl);
                vscore = __riscv_vadd_vv_u32m1(vscore, contrib, vl);
            }

            __riscv_vse32_v_u32m1((uint32_t *)(dst + r * dst_stride + c), vscore, vl);
            processed += (int)vl;
            c += (int)vl;
        }
    }

    return processed;
}
