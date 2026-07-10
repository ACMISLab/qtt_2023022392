/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1005
 * Dataset record id: teacher::codenet_233bc837f2f3e4f8_variant_a::grounded_direct_v1
 * sample_id: codenet_233bc837f2f3e4f8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
unsigned int reduce_stride_gcd_with_gate(const unsigned int *data, int length, int stride, unsigned int gate, unsigned int *used_count) {
    if (used_count) {
        *used_count = 0u;
    }
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0u;
    }

    int i = 0;
    unsigned int g = 0u;
    unsigned int count = 0u;

    while (i < length) {
        unsigned int v = *(data + i);

        if (v >= gate && v != 0u) {
            if (g == 0u) {
                g = v;
            } else {
                unsigned int a = g;
                unsigned int b = v;
                int common_shift = 0;

                while (((a | b) & 1u) == 0u) {
                    a >>= 1;
                    b >>= 1;
                    ++common_shift;
                }

                while ((a & 1u) == 0u) {
                    a >>= 1;
                }

                while (b != 0u) {
                    while ((b & 1u) == 0u) {
                        b >>= 1;
                    }
                    if (a > b) {
                        unsigned int t = a;
                        a = b;
                        b = t;
                    }
                    b -= a;
                }

                g = a << common_shift;
            }
            ++count;
        } else if (g > 1u && ((i / stride) & 1) == 0) {
            g -= 1u;
        }

        i += stride;
    }

    if (used_count) {
        *used_count = count;
    }
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int reduce_stride_gcd_with_gate(const unsigned int *data, int length, int stride, unsigned int gate, unsigned int *used_count)
{
    if (used_count) {
        *used_count = 0u;
    }
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0u;
    }

    unsigned int g = 0u;
    unsigned int count = 0u;
    int total = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    int iter = 0;
    while (iter < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - iter));

        vuint32m1_t v = __riscv_vlse32_v_u32m1(
            (const uint32_t *)(data + (ptrdiff_t)iter * (ptrdiff_t)stride),
            byte_stride,
            vl
        );

        vbool32_t m_ge = __riscv_vmsgeu_vx_u32m1_b32(v, (uint32_t)gate, vl);
        vbool32_t m_ne0 = __riscv_vmsne_vx_u32m1_b32(v, 0u, vl);
        vbool32_t m_qual = __riscv_vmand_mm_b32(m_ge, m_ne0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t parity = __riscv_vand_vx_u32m1(vid, 1u, vl);
        if ((iter & 1) != 0) {
            parity = __riscv_vxor_vx_u32m1(parity, 1u, vl);
        }
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vl);
        vbool32_t m_dec = __riscv_vmand_mm_b32(m_even, __riscv_vmnot_m_b32(m_qual, vl), vl);

        int lane_base = 0;
        while (lane_base < (int)vl) {
            vbool32_t m_ge_lane = __riscv_vmsgeu_vx_u32m1_b32(vid, (uint32_t)lane_base, vl);
            vbool32_t m_after = __riscv_vmand_mm_b32(m_qual, m_ge_lane, vl);
            long q = __riscv_vfirst_m_b32(m_after, vl);
            if (q < 0) {
                if (g > 1u) {
                    size_t dec = __riscv_vcpop_m_b32(__riscv_vmand_mm_b32(m_dec, m_ge_lane, vl), vl);
                    if (dec) {
                        unsigned int d = (unsigned int)dec;
                        unsigned int maxd = g - 1u;
                        if (d >= maxd) {
                            g = 1u;
                        } else {
                            g -= d;
                        }
                    }
                }
                break;
            }

            int idx = (int)q;
            if (g > 1u && idx > lane_base) {
                vbool32_t m_lt_idx = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)idx, vl);
                vbool32_t m_range = __riscv_vmand_mm_b32(m_ge_lane, m_lt_idx, vl);
                size_t dec = __riscv_vcpop_m_b32(__riscv_vmand_mm_b32(m_dec, m_range, vl), vl);
                if (dec) {
                    unsigned int d = (unsigned int)dec;
                    unsigned int maxd = g - 1u;
                    if (d >= maxd) {
                        g = 1u;
                    } else {
                        g -= d;
                    }
                }
            }

            vuint32m1_t vslide = __riscv_vslidedown_vx_u32m1(v, (size_t)idx, vl);
            uint32_t valbuf[1];
            __riscv_vse32_v_u32m1(valbuf, vslide, 1);
            unsigned int vv = (unsigned int)valbuf[0];

            if (vv >= gate && vv != 0u) {
                if (g == 0u) {
                    g = vv;
                } else {
                    unsigned int a = g;
                    unsigned int b = vv;
                    unsigned int common_shift = 0u;

                    while (((a | b) & 1u) == 0u) {
                        a >>= 1;
                        b >>= 1;
                        ++common_shift;
                    }
                    while ((a & 1u) == 0u) {
                        a >>= 1;
                    }
                    while (b != 0u) {
                        while ((b & 1u) == 0u) {
                            b >>= 1;
                        }
                        if (a > b) {
                            unsigned int t = a;
                            a = b;
                            b = t;
                        }
                        b -= a;
                    }
                    g = a << common_shift;
                }
                ++count;
            }

            lane_base = idx + 1;
        }

        iter += (int)vl;
    }

    if (used_count) {
        *used_count = count;
    }
    return g;
}
