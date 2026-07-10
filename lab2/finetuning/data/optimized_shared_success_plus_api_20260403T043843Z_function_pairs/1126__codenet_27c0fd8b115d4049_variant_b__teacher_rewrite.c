/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1126
 * Dataset record id: teacher::codenet_27c0fd8b115d4049_variant_b::grounded_direct_v1
 * sample_id: codenet_27c0fd8b115d4049_variant_b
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
void collapse_neighborhood_digits(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int total = 0;
            int nr = r - 1;
            while (nr <= r + 1) {
                int nc = c - 1;
                while (nc <= c + 1) {
                    if ((unsigned int)nr < (unsigned int)rows &&
                        (unsigned int)nc < (unsigned int)cols) {
                        int x = src[nr * stride + nc];
                        unsigned int v = (x < 0) ? (unsigned int)(-(long long)x) : (unsigned int)x;
                        while (v > 9u) {
                            unsigned int s = 0u;
                            while (v != 0u) {
                                s += v % 10u;
                                v /= 10u;
                            }
                            v = s;
                        }
                        total += (int)v;
                    }
                    nc++;
                }
                nr++;
            }
            dst[r * stride + c] = total;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void collapse_neighborhood_digits(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int total = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        if ((unsigned)nr < (unsigned)rows && (unsigned)nc < (unsigned)cols) {
                            unsigned int v = (unsigned int)src[nr * stride + nc];
                            if ((int)v < 0) {
                                v = 0u - v;
                            }
                            unsigned int rem = v % 9u;
                            unsigned int dig = (v == 0u) ? 0u : (rem ? rem : 9u);
                            total += (int)dig;
                        }
                    }
                }
                dst[r * stride + c] = total;
            }
        }
        return;
    }

    // Top row (r = 0)
    {
        const int r = 0;
        for (int c = 0; c < cols; ++c) {
            int total = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if ((unsigned)nr < (unsigned)rows && (unsigned)nc < (unsigned)cols) {
                        unsigned int v = (unsigned int)src[nr * stride + nc];
                        if ((int)v < 0) {
                            v = 0u - v;
                        }
                        unsigned int rem = v % 9u;
                        unsigned int dig = (v == 0u) ? 0u : (rem ? rem : 9u);
                        total += (int)dig;
                    }
                }
            }
            dst[r * stride + c] = total;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        // Left edge column (c = 0)
        {
            const int c = 0;
            int total = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if ((unsigned)nr < (unsigned)rows && (unsigned)nc < (unsigned)cols) {
                        unsigned int v = (unsigned int)src[nr * stride + nc];
                        if ((int)v < 0) {
                            v = 0u - v;
                        }
                        unsigned int rem = v % 9u;
                        unsigned int dig = (v == 0u) ? 0u : (rem ? rem : 9u);
                        total += (int)dig;
                    }
                }
            }
            dst[r * stride + c] = total;
        }

        const int *rowm1 = src + (r - 1) * stride;
        const int *row0 = src + r * stride;
        const int *rowp1 = src + (r + 1) * stride;

        int c = 1;
        while (c < cols - 1) {
            const size_t vl = __riscv_vsetvl_e32m8((size_t)((cols - 1) - c));
            const vuint32m8_t vzero = __riscv_vmv_v_x_u32m8(0u, vl);
            vuint32m8_t vacc = vzero;

            const unsigned int *p00 = (const unsigned int *)(rowm1 + (c - 1));
            const unsigned int *p01 = (const unsigned int *)(rowm1 + c);
            const unsigned int *p02 = (const unsigned int *)(rowm1 + (c + 1));
            const unsigned int *p10 = (const unsigned int *)(row0 + (c - 1));
            const unsigned int *p11 = (const unsigned int *)(row0 + c);
            const unsigned int *p12 = (const unsigned int *)(row0 + (c + 1));
            const unsigned int *p20 = (const unsigned int *)(rowp1 + (c - 1));
            const unsigned int *p21 = (const unsigned int *)(rowp1 + c);
            const unsigned int *p22 = (const unsigned int *)(rowp1 + (c + 1));

            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p00, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p01, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p02, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p10, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p11, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p12, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p20, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p21, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }
            {
                vuint32m8_t vx = __riscv_vle32_v_u32m8(p22, vl);
                vuint32m8_t sign = __riscv_vsrl_vx_u32m8(vx, 31, vl);
                vuint32m8_t signmask = __riscv_vsub_vv_u32m8(vzero, sign, vl);
                vuint32m8_t vabs = __riscv_vsub_vv_u32m8(__riscv_vxor_vv_u32m8(vx, signmask, vl), signmask, vl);
                vuint32m8_t rem = __riscv_vremu_vx_u32m8(vabs, 9u, vl);
                vbool4_t m_rem0 = __riscv_vmseq_vx_u32m8_b4(rem, 0u, vl);
                vuint32m8_t vdig = __riscv_vmerge_vxm_u32m8(rem, 9u, m_rem0, vl);
                vbool4_t m_abs0 = __riscv_vmseq_vx_u32m8_b4(vabs, 0u, vl);
                vdig = __riscv_vmerge_vxm_u32m8(vdig, 0u, m_abs0, vl);
                vacc = __riscv_vadd_vv_u32m8(vacc, vdig, vl);
            }

            __riscv_vse32_v_u32m8((unsigned int *)(dst + r * stride + c), vacc, vl);
            c += (int)vl;
        }

        // Right edge column (c = cols - 1)
        {
            const int c_right = cols - 1;
            int total = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                for (int nc = c_right - 1; nc <= c_right + 1; ++nc) {
                    if ((unsigned)nr < (unsigned)rows && (unsigned)nc < (unsigned)cols) {
                        unsigned int v = (unsigned int)src[nr * stride + nc];
                        if ((int)v < 0) {
                            v = 0u - v;
                        }
                        unsigned int rem = v % 9u;
                        unsigned int dig = (v == 0u) ? 0u : (rem ? rem : 9u);
                        total += (int)dig;
                    }
                }
            }
            dst[r * stride + c_right] = total;
        }
    }

    // Bottom row (r = rows - 1)
    {
        const int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int total = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if ((unsigned)nr < (unsigned)rows && (unsigned)nc < (unsigned)cols) {
                        unsigned int v = (unsigned int)src[nr * stride + nc];
                        if ((int)v < 0) {
                            v = 0u - v;
                        }
                        unsigned int rem = v % 9u;
                        unsigned int dig = (v == 0u) ? 0u : (rem ? rem : 9u);
                        total += (int)dig;
                    }
                }
            }
            dst[r * stride + c] = total;
        }
    }
}
