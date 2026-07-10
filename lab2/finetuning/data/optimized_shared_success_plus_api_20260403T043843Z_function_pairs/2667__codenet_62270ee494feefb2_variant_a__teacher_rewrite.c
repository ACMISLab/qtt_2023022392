/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2667
 * Dataset record id: teacher::codenet_62270ee494feefb2_variant_a::grounded_direct_v1
 * sample_id: codenet_62270ee494feefb2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int bitflip_stride_reduce(const unsigned int *src_a, const unsigned int *src_b, int count, int stride, int threshold, int *flagged_offsets)
{
    int i = 0;
    int total_flips = 0;
    int flagged = 0;

    if (count <= 0 || stride <= 0) {
        return 0;
    }

    while (i < count) {
        int offset = i * stride;
        unsigned int diff = src_a[offset] ^ src_b[offset];
        int flips = 0;

        while (diff != 0U) {
            diff &= (diff - 1U);
            flips++;
        }

        total_flips += flips;
        if (flips >= threshold) {
            if (flagged_offsets != 0) {
                flagged_offsets[flagged] = offset;
            }
            flagged++;
        }

        i++;
    }

    return total_flips + flagged;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bitflip_stride_reduce(const unsigned int *src_a, const unsigned int *src_b, int count, int stride, int threshold, int *flagged_offsets)
{
    if (count <= 0 || stride <= 0) {
        return 0;
    }

    const uint32_t *a_base = (const uint32_t *)src_a;
    const uint32_t *b_base = (const uint32_t *)src_b;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vflip_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    int flagged = 0;
    int i = 0;

    const int flag_all = (threshold <= 0);
    const int flag_none = (threshold > 32);
    const uint32_t uthresh = (uint32_t)threshold;

    while (i < count) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int base_offset = i * stride;

        const vuint32m1_t va = __riscv_vlse32_v_u32m1(a_base + base_offset, byte_stride, vl);
        const vuint32m1_t vb = __riscv_vlse32_v_u32m1(b_base + base_offset, byte_stride, vl);
        const vuint32m1_t vdiff = __riscv_vxor_vv_u32m1(va, vb, vl);

        vuint32m1_t x = vdiff;
        vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
        t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
        x = __riscv_vsub_vv_u32m1(x, t, vl);

        t = __riscv_vsrl_vx_u32m1(x, 2, vl);
        t = __riscv_vand_vx_u32m1(t, 0x33333333u, vl);
        x = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);

        t = __riscv_vsrl_vx_u32m1(x, 4, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);

        t = __riscv_vsrl_vx_u32m1(x, 8, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        t = __riscv_vsrl_vx_u32m1(x, 16, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);

        const vuint32m1_t vflips = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);
        vflip_acc = __riscv_vadd_vv_u32m1(vflip_acc, vflips, vl);

        if (!flag_none) {
            vbool32_t m_flag;
            if (flag_all) {
                m_flag = __riscv_vmsne_vx_u32m1_b32(vflips, 0xFFFFFFFFu, vl);
            } else {
                m_flag = __riscv_vmsgeu_vx_u32m1_b32(vflips, uthresh, vl);
            }

            const unsigned long nflag = __riscv_vcpop_m_b32(m_flag, vl);
            if (nflag != 0) {
                if (flagged_offsets != 0) {
                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t voff = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                    voff = __riscv_vmul_vx_u32m1(voff, (uint32_t)stride, vl);

                    const vuint32m1_t vcomp = __riscv_vcompress_vm_u32m1(voff, m_flag, vl);
                    __riscv_vse32_v_u32m1((uint32_t *)(flagged_offsets + flagged), vcomp,
                                          (size_t)nflag);
                }
                flagged += (int)nflag;
            }
        }

        i += (int)vl;
    }

    const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    const vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vflip_acc, vzero, vlmax);
    const uint32_t total_flips = __riscv_vmv_x_s_u32m1_u32(vsum);

    return (int)total_flips + flagged;
}
