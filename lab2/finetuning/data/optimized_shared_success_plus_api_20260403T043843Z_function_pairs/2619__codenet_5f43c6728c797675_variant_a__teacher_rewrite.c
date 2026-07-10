/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2619
 * Dataset record id: teacher::codenet_5f43c6728c797675_variant_a::grounded_direct_v1
 * sample_id: codenet_5f43c6728c797675_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int lowercase_stride_score(char *a, int n, int stride)
{
    if (a == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int changed = 0;
    int score = 0;

    for (int i = 0; i < n; i += stride) {
        unsigned char ch = (unsigned char)a[i];

        if (ch >= 'A' && ch <= 'Z') {
            ch = (unsigned char)(ch + ('a' - 'A'));
            a[i] = (char)ch;
            changed++;
        } else if (ch == '_') {
            a[i] = '-';
            ch = (unsigned char)'-';
        }

        score += (int)ch * (i + 1);
    }

    return score + changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lowercase_stride_score(char *a, int n, int stride)
{
    if (a == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int changed = 0;

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride;

    uint64_t score_tail = 0;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)count);
    int k = 0;

    vuint64m8_t vscore = __riscv_vmv_v_x_u64m8(0, vlmax);

    for (; k + (int)vlmax <= count; k += (int)vlmax) {
        const uint8_t *base = (const uint8_t *)a + (ptrdiff_t)k * byte_stride;

        vuint8m1_t vch = __riscv_vlse8_v_u8m1(base, byte_stride, vlmax);

        vbool8_t m_ge_A = __riscv_vmsgeu_vx_u8m1_b8(vch, (uint8_t)'A', vlmax);
        vbool8_t m_le_Z = __riscv_vmsleu_vx_u8m1_b8(vch, (uint8_t)'Z', vlmax);
        vbool8_t m_upper = __riscv_vmand_mm_b8(m_ge_A, m_le_Z, vlmax);
        vbool8_t m_us = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'_', vlmax);

        changed += (int)__riscv_vcpop_m_b8(m_upper, vlmax);

        vuint8m1_t v_lower = __riscv_vadd_vx_u8m1(vch, (uint8_t)('a' - 'A'), vlmax);
        vuint8m1_t v_new = __riscv_vmerge_vvm_u8m1(vch, v_lower, m_upper, vlmax);
        v_new = __riscv_vmerge_vxm_u8m1(v_new, (uint8_t)'-', m_us, vlmax);

        __riscv_vsse8_v_u8m1((uint8_t *)((uintptr_t)base), byte_stride, v_new, vlmax);

        vuint32m4_t vch32 = __riscv_vzext_vf4_u32m4(v_new, vlmax);
        vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
        vuint32m4_t vk = __riscv_vadd_vx_u32m4(vid, (uint32_t)k, vlmax);
        vuint32m4_t vidx = __riscv_vmul_vx_u32m4(vk, (uint32_t)stride, vlmax);
        vuint32m4_t vweight = __riscv_vadd_vx_u32m4(vidx, 1u, vlmax);

        vuint64m8_t vprod = __riscv_vwmulu_vv_u64m8(vch32, vweight, vlmax);
        vscore = __riscv_vadd_vv_u64m8(vscore, vprod, vlmax);
    }

    for (; k < count; ++k) {
        const int idx = k * stride;
        unsigned char ch = (unsigned char)a[idx];

        if (ch >= 'A' && ch <= 'Z') {
            ch = (unsigned char)(ch + ('a' - 'A'));
            a[idx] = (char)ch;
            changed++;
        } else if (ch == '_') {
            a[idx] = '-';
            ch = (unsigned char)'-';
        }

        score_tail += (uint64_t)ch * (uint64_t)(idx + 1);
    }

    vuint64m1_t vred = __riscv_vredsum_vs_u64m8_u64m1(vscore, __riscv_vmv_v_x_u64m1(0, 1), vlmax);
    uint64_t score_vec = __riscv_vmv_x_s_u64m1_u64(vred);

    uint64_t score_total = score_tail + score_vec;
    return (int)(score_total + (uint64_t)changed);
}
