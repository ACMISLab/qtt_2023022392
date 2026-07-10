/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7058
 * Dataset record id: teacher::codenet_bc6b66254024760d_variant_a::grounded_direct_v1
 * sample_id: codenet_bc6b66254024760d_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int accumulate_strided_bit_mismatch(const unsigned int *a,
                                    const unsigned int *b,
                                    int count,
                                    int stride,
                                    int threshold,
                                    int *flags)
{
    int total = 0;
    if (a == 0 || b == 0 || flags == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    const unsigned int *pa = a;
    const unsigned int *pb = b;

    for (int i = 0; i < count; ++i) {
        unsigned int diff = (*pa) ^ (*pb);
        int bits = 0;

        for (int bit = 0; bit < (int)(sizeof(unsigned int) * 8); ++bit) {
            bits += (int)((diff >> bit) & 1u);
        }

        if (bits >= threshold) {
            flags[i] = 1;
            total += bits;
        } else {
            flags[i] = 0;
            total += bits >> 1;
        }

        pa += stride;
        pb += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int accumulate_strided_bit_mismatch(const unsigned int *a,
                                   const unsigned int *b,
                                   int count,
                                   int stride,
                                   int threshold,
                                   int *flags)
{
    if (a == 0 || b == 0 || flags == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);

    if (threshold <= 0) {
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            vuint32m1_t va = __riscv_vlse32_v_u32m1((const uint32_t *)(a + (size_t)i * (size_t)stride), byte_stride, vl);
            vuint32m1_t vb = __riscv_vlse32_v_u32m1((const uint32_t *)(b + (size_t)i * (size_t)stride), byte_stride, vl);

            vuint32m1_t x = __riscv_vxor_vv_u32m1(va, vb, vl);

            vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
            t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
            x = __riscv_vsub_vv_u32m1(x, t, vl);

            vuint32m1_t x1 = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
            vuint32m1_t x2 = __riscv_vsrl_vx_u32m1(x, 2, vl);
            x2 = __riscv_vand_vx_u32m1(x2, 0x33333333u, vl);
            x = __riscv_vadd_vv_u32m1(x1, x2, vl);

            t = __riscv_vsrl_vx_u32m1(x, 4, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);

            t = __riscv_vsrl_vx_u32m1(x, 8, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            t = __riscv_vsrl_vx_u32m1(x, 16, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            x = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);

            vint32m1_t vflags = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflags, vl);

            vuint64m2_t add64 = __riscv_vwaddu_vx_u64m2(x, 0, vl);
            vacc = __riscv_vadd_vv_u64m2(vacc, add64, vl);

            i += (int)vl;
        }
    } else {
        const uint32_t thrm1 = (uint32_t)(threshold - 1);

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            vuint32m1_t va = __riscv_vlse32_v_u32m1((const uint32_t *)(a + (size_t)i * (size_t)stride), byte_stride, vl);
            vuint32m1_t vb = __riscv_vlse32_v_u32m1((const uint32_t *)(b + (size_t)i * (size_t)stride), byte_stride, vl);

            vuint32m1_t x = __riscv_vxor_vv_u32m1(va, vb, vl);

            vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
            t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
            x = __riscv_vsub_vv_u32m1(x, t, vl);

            vuint32m1_t x1 = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
            vuint32m1_t x2 = __riscv_vsrl_vx_u32m1(x, 2, vl);
            x2 = __riscv_vand_vx_u32m1(x2, 0x33333333u, vl);
            x = __riscv_vadd_vv_u32m1(x1, x2, vl);

            t = __riscv_vsrl_vx_u32m1(x, 4, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);

            t = __riscv_vsrl_vx_u32m1(x, 8, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            t = __riscv_vsrl_vx_u32m1(x, 16, vl);
            x = __riscv_vadd_vv_u32m1(x, t, vl);
            x = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);

            vbool32_t m_ge = __riscv_vmsgtu_vx_u32m1_b32(x, thrm1, vl);

            vint32m1_t vflags = __riscv_vmv_v_x_i32m1(0, vl);
            vflags = __riscv_vmerge_vxm_i32m1(vflags, 1, m_ge, vl);
            __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflags, vl);

            vuint32m1_t half = __riscv_vsrl_vx_u32m1(x, 1, vl);
            vuint32m1_t add = __riscv_vmerge_vvm_u32m1(half, x, m_ge, vl);

            vuint64m2_t add64 = __riscv_vwaddu_vx_u64m2(add, 0, vl);
            vacc = __riscv_vadd_vv_u64m2(vacc, add64, vl);

            i += (int)vl;
        }
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
    uint64_t out_buf[1];
    __riscv_vse64_v_u64m1(out_buf, vred, 1);
    return (int)out_buf[0];
}
