/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4184
 * Dataset record id: teacher::codenet_a09ab66c15ef8341_variant_a::grounded_direct_v1
 * sample_id: codenet_a09ab66c15ef8341_variant_a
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
unsigned int reduce_weighted_stride_bits(const unsigned int *arr, int n, int stride, unsigned int base, unsigned int exp) {
    if (arr == 0 || n <= 0) {
        return 0u;
    }

    int step = (stride > 0) ? stride : 1;
    unsigned int acc = 0u;
    unsigned int factor = base;
    int bit_index = 0;

    while (exp != 0u) {
        int offset = bit_index % step;

        if ((exp & 1u) != 0u) {
            int i = offset;
            while (i < n) {
                unsigned int v = arr[i];
                if ((v & 1u) != 0u) {
                    acc += v * factor;
                } else {
                    acc += v + factor;
                }
                i += step;
            }
        }

        exp >>= 1;
        factor *= factor;
        bit_index++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int reduce_weighted_stride_bits(const unsigned int *arr, int n, int stride, unsigned int base, unsigned int exp)
{
    if (arr == 0 || n <= 0) {
        return 0u;
    }

    int step = (stride > 0) ? stride : 1;
    unsigned int acc = 0u;
    unsigned int factor = base;
    int bit_index = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(uint32_t);

    while (exp != 0u) {
        int offset = bit_index % step;

        if ((exp & 1u) != 0u && offset < n) {
            int count = ((n - 1 - offset) / step) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vl);

            for (int processed = 0; processed < count; processed += (int)vl) {
                vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vidx, (uint32_t)processed, vl);
                vbool32_t m_lane = __riscv_vmsltu_vx_u32m1_b32(vpos, (uint32_t)count, vl);

                const uint32_t *base_ptr = (const uint32_t *)(arr + offset + processed * step);
                vuint32m1_t vv = __riscv_vlse32_v_u32m1_m(m_lane, base_ptr, byte_stride, vl);

                vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vv, 1u, vl);
                vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vlsb, 0u, vl);
                vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vl);
                m_odd = __riscv_vmand_mm_b32(m_odd, m_lane, vl);
                m_even = __riscv_vmand_mm_b32(m_even, m_lane, vl);

                vuint32m1_t vodd_term = __riscv_vmul_vx_u32m1(vv, factor, vl);
                vuint32m1_t veven_term = __riscv_vadd_vx_u32m1(vv, factor, vl);

                vacc = __riscv_vadd_vv_u32m1_m(m_odd, vacc, vodd_term, vl);
                vacc = __riscv_vadd_vv_u32m1_m(m_even, vacc, veven_term, vl);
            }

            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t vres = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vl);
            acc += (unsigned int)__riscv_vmv_x_s_u32m1_u32(vres);
        }

        exp >>= 1;
        factor *= factor;
        bit_index++;
    }

    return acc;
}
