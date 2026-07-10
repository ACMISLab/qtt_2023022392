/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2687
 * Dataset record id: teacher::codenet_62d776f5be85632c_variant_a::grounded_direct_v1
 * sample_id: codenet_62d776f5be85632c_variant_a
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
int reduce_stride_select_checksum(const int *src, int *selected, int length, int stride, int pivot)
{
    unsigned int hash = 0u;
    int i = 0;
    int out = 0;

    if (stride <= 0) {
        stride = 1;
    }

    while (i < length) {
        int v = src[i];
        if (v >= pivot) {
            int adjusted = v - pivot;
            selected[out] = adjusted;
            hash = (hash + (unsigned int)(adjusted + out)) & 0xffu;
            out++;
        } else {
            hash = (hash + (unsigned int)((pivot - v) ^ (i + 1))) & 0xffu;
        }
        i += stride;
    }

    return (int)(((hash ^ 0xffu) + 1u) & 0xffu);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_select_checksum(const int *src, int *selected, int length, int stride, int pivot)
{
    uint32_t hash_terms = 0u;
    int out = 0;

    if (stride <= 0) {
        stride = 1;
    }
    if (length <= 0) {
        return 0;
    }

    int total_steps = (length + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int step = 0; step < total_steps;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_steps - step));
        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)step * (ptrdiff_t)stride);

        vint32m1_t vs_i = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vuint32m1_t vs_u = __riscv_vlse32_v_u32m1((const uint32_t *)base, byte_stride, vl);
        vbool32_t m_sel = __riscv_vmsge_vx_i32m1_b32(vs_i, pivot, vl);
        size_t cnt = __riscv_vcpop_m_b32(m_sel, vl);

        vuint32m1_t vpivot_u = __riscv_vmv_v_x_u32m1((uint32_t)pivot, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
        uint32_t base_idx = (uint32_t)((uint64_t)(uint32_t)step * (uint64_t)(uint32_t)stride + 1ull);
        vidx = __riscv_vadd_vx_u32m1(vidx, base_idx, vl);

        vuint32m1_t vdiff_u = __riscv_vsub_vv_u32m1(vpivot_u, vs_u, vl);
        vuint32m1_t vxor = __riscv_vxor_vv_u32m1(vdiff_u, vidx, vl);
        vuint32m1_t vcontrib = vxor;

        if (cnt != 0) {
            vuint32m1_t vadj_u = __riscv_vsub_vv_u32m1(vs_u, vpivot_u, vl);
            vuint32m1_t vpacked = __riscv_vcompress_vm_u32m1(vadj_u, m_sel, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(selected + out), vpacked, cnt);

            hash_terms += (uint32_t)out * (uint32_t)cnt;
            hash_terms += ((uint32_t)cnt * (uint32_t)(cnt - 1u)) / 2u;
            out += (int)cnt;

            vcontrib = __riscv_vmerge_vvm_u32m1(vxor, vadj_u, m_sel, vl);
        }
        vacc = __riscv_vadd_vv_u32m1(vacc, vcontrib, vl);

        step += (int)vl;
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    uint32_t sum = __riscv_vmv_x_s_u32m1_u32(vsum);

    uint32_t hash = (sum + hash_terms) & 0xffu;
    return (int)(((hash ^ 0xffu) + 1u) & 0xffu);
}
