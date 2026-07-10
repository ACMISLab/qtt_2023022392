/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1377
 * Dataset record id: teacher::codenet_31724d6f4e04f502_variant_a::grounded_direct_v1
 * sample_id: codenet_31724d6f4e04f502_variant_a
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
int prefix_clamped_strided_sum(const int *block_len, int block_count, const int *samples, int stride, int stop_block, int stop_offset, int clamp) {
    if (!block_len || !samples || block_count <= 0 || stride <= 0 || stop_block < 0) {
        return 0;
    }

    if (stop_block >= block_count) {
        stop_block = block_count - 1;
    }

    int total = 0;
    int base = 0;

    for (int b = 0; b <= stop_block; ++b) {
        int len = block_len[b];
        if (len < 0) {
            len = 0;
        }

        int limit = len;
        if (b == stop_block) {
            limit = stop_offset + 1;
            if (limit < 0) {
                limit = 0;
            }
            if (limit > len) {
                limit = len;
            }
        }

        for (int i = 0; i < limit; ++i) {
            int v = samples[(base + i) * stride];
            if (v > clamp) {
                total += clamp;
            } else if (v > 0) {
                total += v;
            }
        }

        base += len;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prefix_clamped_strided_sum(const int *block_len, int block_count, const int *samples, int stride, int stop_block, int stop_offset, int clamp)
{
    if (!block_len || !samples || block_count <= 0 || stride <= 0 || stop_block < 0) {
        return 0;
    }

    if (stop_block >= block_count) {
        stop_block = block_count - 1;
    }

    int base = 0;

    const int32_t *samples32 = (const int32_t *)samples;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int b = 0; b <= stop_block; ++b) {
        int len = block_len[b];
        if (len < 0) {
            len = 0;
        }

        int limit = len;
        if (b == stop_block) {
            limit = stop_offset + 1;
            if (limit < 0) {
                limit = 0;
            }
            if (limit > len) {
                limit = len;
            }
        }

        if (limit > 0) {
            const int32_t *block_base = samples32 + (ptrdiff_t)base * (ptrdiff_t)stride;
            for (int i = 0; i < limit;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
                const int32_t *p = block_base + (ptrdiff_t)i * (ptrdiff_t)stride;
                vint32m1_t vs = __riscv_vlse32_v_i32m1(p, byte_stride, vl);

                vbool32_t m_gt_clamp = __riscv_vmsgt_vx_i32m1_b32(vs, clamp, vl);
                vbool32_t m_gt_0 = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
                vbool32_t m_not_clamp = __riscv_vmnot_m_b32(m_gt_clamp, vl);
                vbool32_t m_take_v = __riscv_vmand_mm_b32(m_gt_0, m_not_clamp, vl);

                vint32m1_t vadd = __riscv_vmv_v_x_i32m1(0, vl);
                vadd = __riscv_vmerge_vvm_i32m1(vadd, vs, m_take_v, vl);
                vadd = __riscv_vmerge_vxm_i32m1(vadd, clamp, m_gt_clamp, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

                i += (int)vl;
            }
        }

        base += len;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, vred, 1);
    return (int)total;
}
