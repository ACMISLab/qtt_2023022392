/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2841
 * Dataset record id: teacher::codenet_686937ef1242c310_variant_a::grounded_direct_v1
 * sample_id: codenet_686937ef1242c310_variant_a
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
int reduce_strided_mask_activity(const unsigned int *src, int len, int stride, int bit_limit, int threshold, int *active) {
    int sum = 0;
    if (src == 0 || len <= 0 || stride <= 0) {
        return 0;
    }
    if (bit_limit < 1) {
        bit_limit = 1;
    } else if (bit_limit > 32) {
        bit_limit = 32;
    }

    for (int i = 0; i < len; ++i) {
        unsigned int v = src[i * stride];
        int ones = 0;

        for (int b = 0; b < bit_limit; ++b) {
            if ((v & (1u << b)) != 0u) {
                ones++;
            }
        }

        if (ones > threshold) {
            sum += threshold;
        } else {
            sum += ones;
        }

        if (active != 0) {
            active[i] = (ones >= threshold) ? 1 : 0;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_mask_activity(const unsigned int *src, int len, int stride, int bit_limit, int threshold, int *active)
{
    if (src == 0 || len <= 0 || stride <= 0) {
        return 0;
    }
    if (bit_limit < 1) {
        bit_limit = 1;
    } else if (bit_limit > 32) {
        bit_limit = 32;
    }

    const uint32_t mask = (bit_limit >= 32) ? 0xFFFFFFFFu : ((1u << bit_limit) - 1u);
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vuint32m1_t v = __riscv_vlse32_v_u32m1(
            (const uint32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        v = __riscv_vand_vx_u32m1(v, mask, vl);

        vuint32m1_t x = v;
        vuint32m1_t tmp = __riscv_vsrl_vx_u32m1(x, 1, vl);
        tmp = __riscv_vand_vx_u32m1(tmp, 0x55555555u, vl);
        x = __riscv_vsub_vv_u32m1(x, tmp, vl);

        tmp = __riscv_vsrl_vx_u32m1(x, 2, vl);
        tmp = __riscv_vand_vx_u32m1(tmp, 0x33333333u, vl);
        x = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
        x = __riscv_vadd_vv_u32m1(x, tmp, vl);

        tmp = __riscv_vsrl_vx_u32m1(x, 4, vl);
        x = __riscv_vadd_vv_u32m1(x, tmp, vl);
        x = __riscv_vand_vx_u32m1(x, 0x0F0F0F0Fu, vl);

        tmp = __riscv_vsrl_vx_u32m1(x, 8, vl);
        x = __riscv_vadd_vv_u32m1(x, tmp, vl);
        tmp = __riscv_vsrl_vx_u32m1(x, 16, vl);
        x = __riscv_vadd_vv_u32m1(x, tmp, vl);

        vuint32m1_t ones_u = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);
        vint32m1_t ones = __riscv_vreinterpret_v_u32m1_i32m1(ones_u);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(ones, threshold, vl);
        vint32m1_t vadd = __riscv_vmerge_vxm_i32m1(ones, threshold, m_gt, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

        if (active != 0) {
            vbool32_t m_act = __riscv_vmsge_vx_i32m1_b32(ones, threshold, vl);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t va = __riscv_vmerge_vxm_i32m1(vz, 1, m_act, vl);
            __riscv_vse32_v_i32m1(active + i, va, vl);
        }

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, red, 1);
    return (int)out;
}
