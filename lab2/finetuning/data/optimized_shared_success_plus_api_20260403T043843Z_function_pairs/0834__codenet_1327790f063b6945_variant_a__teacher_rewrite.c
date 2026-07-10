/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0834
 * Dataset record id: teacher::codenet_1327790f063b6945_variant_a::grounded_direct_v1
 * sample_id: codenet_1327790f063b6945_variant_a
 * split: train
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
int compact_stride_blocks(const int *arr, int arrSize, int stride, int threshold, int *compacted, int *blockPrefix)
{
    if (!arr || !compacted || !blockPrefix || arrSize <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int write = 0;
    int block = 0;
    int prefix = 0;

    for (int start = 0; start < arrSize; start += stride) {
        int end = start + stride;
        if (end > arrSize) {
            end = arrSize;
        }

        int local = 0;
        for (int i = start; i < end; ++i) {
            int v = arr[i];
            if (v >= threshold) {
                compacted[write++] = v;
                local += v;
            } else if (i > start && v > arr[i - 1]) {
                local += v - arr[i - 1];
            } else {
                local -= (threshold - v) / 2;
            }
        }

        prefix += local;
        blockPrefix[block++] = prefix;
    }

    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_stride_blocks(const int *arr, int arrSize, int stride, int threshold, int *compacted, int *blockPrefix)
{
    if (!arr || !compacted || !blockPrefix || arrSize <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int write = 0;
    int block = 0;
    int prefix = 0;

    for (int start = 0; start < arrSize; start += stride) {
        int end = start + stride;
        if (end > arrSize) {
            end = arrSize;
        }

        int local = 0;
        int v0 = arr[start];
        if (v0 >= threshold) {
            compacted[write++] = v0;
            local += v0;
        } else {
            local -= (threshold - v0) / 2;
        }

        int i0 = start + 1;
        if (i0 < end) {
            int len = end - i0;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int off = 0; off < len; off += (int)vlmax) {
                int rem = len - off;
                vbool32_t m_act =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                const int32_t *p = (const int32_t *)(arr + i0 + off);
                vint32m1_t v = __riscv_vle32_v_i32m1_m(m_act, p, vlmax);
                v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(m_act, vlmax), vlmax);

                const int32_t *pprev = (const int32_t *)(arr + i0 + off - 1);
                vint32m1_t vprev = __riscv_vle32_v_i32m1_m(m_act, pprev, vlmax);
                vprev = __riscv_vmerge_vxm_i32m1(vprev, 0, __riscv_vmnot_m_b32(m_act, vlmax), vlmax);

                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, threshold, vlmax);
                vbool32_t m_keep = __riscv_vmand_mm_b32(m_ge, m_act, vlmax);

                size_t kept = __riscv_vcpop_m_b32(m_keep, vlmax);
                if (kept) {
                    vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_keep, vlmax);
                    __riscv_vse32_v_i32m1((int32_t *)(compacted + write), packed, kept);
                    write += (int)kept;
                }

                vint32m1_t vkeep = __riscv_vmerge_vvm_i32m1(vzero, v, m_keep, vlmax);

                vbool32_t m_nkeep =
                    __riscv_vmand_mm_b32(m_act, __riscv_vmnot_m_b32(m_keep, vlmax), vlmax);
                vbool32_t m_gtprev = __riscv_vmsgt_vv_i32m1_b32(v, vprev, vlmax);
                vbool32_t m_inc = __riscv_vmand_mm_b32(m_nkeep, m_gtprev, vlmax);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v, vprev, vlmax);
                vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vdiff, m_inc, vlmax);

                vbool32_t m_else =
                    __riscv_vmand_mm_b32(m_nkeep, __riscv_vmnot_m_b32(m_inc, vlmax), vlmax);
                vint32m1_t vthdiff = __riscv_vrsub_vx_i32m1(v, threshold, vlmax);
                vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vthdiff, 1, vlmax);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vhalf, vlmax);
                vint32m1_t velse = __riscv_vmerge_vvm_i32m1(vzero, vneg, m_else, vlmax);

                vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vkeep, vinc, vlmax);
                vcontrib = __riscv_vadd_vv_i32m1(vcontrib, velse, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
            }

            vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero1, vlmax);
            int32_t sum_s = 0;
            __riscv_vse32_v_i32m1(&sum_s, vs, 1);
            local += (int)sum_s;
        }

        prefix += local;
        blockPrefix[block++] = prefix;
    }

    return write;
}
