/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2691
 * Dataset record id: teacher::codenet_62f39019b4482b57_variant_a::grounded_direct_v1
 * sample_id: codenet_62f39019b4482b57_variant_a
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
int mark_harmonic_winners(const int *values, int n, unsigned char *mask, int stride, long long *reduction) {
    if (values == 0 || mask == 0 || reduction == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    if (n == 0) {
        *reduction = 0;
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }
    mask[0] = 0;

    for (int anchor = 1; anchor < n; ++anchor) {
        if (mask[anchor] == 0) {
            continue;
        }

        int hop = anchor + 1;
        int running_max = values[anchor];

        for (int pos = anchor + hop; pos < n; pos += hop) {
            if (values[pos] <= running_max) {
                mask[pos] = 0;
            } else {
                running_max = values[pos];
            }
        }
    }

    long long sum = 0;
    int kept = 0;

    for (int i = 0; i < n; i += stride) {
        if (mask[i]) {
            sum += (long long)values[i] * (i + 1);
            ++kept;
        } else if (i + 1 < n && mask[i + 1]) {
            sum += values[i + 1];
        }
    }

    *reduction = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_harmonic_winners(const int *values, int n, unsigned char *mask, int stride, long long *reduction)
{
    if (values == 0 || mask == 0 || reduction == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    if (n == 0) {
        *reduction = 0;
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(mask + i), vone, vl);
        i += (int)vl;
    }
    mask[0] = 0;

    for (int anchor = 1; anchor < n; ++anchor) {
        if (mask[anchor] == 0) {
            continue;
        }

        int hop = anchor + 1;
        int running_max = values[anchor];

        for (int pos = anchor + hop; pos < n; pos += hop) {
            if (values[pos] <= running_max) {
                mask[pos] = 0;
            } else {
                running_max = values[pos];
            }
        }
    }

    const int used = (n - 1) / stride + 1;
    ptrdiff_t byte_stride_vals = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    ptrdiff_t byte_stride_mask = (ptrdiff_t)stride;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    const vuint32mf2_t vid = __riscv_vid_v_u32mf2(vlmax);
    const vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vlmax);
    const vuint8mf8_t vzero8 = __riscv_vmv_v_x_u8mf8(0, vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);

    vint64m1_t vsum = vzero64;
    vint64m1_t vkept = vzero64;

    for (int j = 0; j < used; j += (int)vlmax) {
        const size_t remaining = (size_t)(used - j);
        vbool64_t m_active = __riscv_vmsltu_vx_u32mf2_b64(vid, remaining, vlmax);

        const int idx_base = j * stride;
        const int32_t *base_vals = (const int32_t *)(values + idx_base);
        const uint8_t *base_mask = (const uint8_t *)(mask + idx_base);

        vint32mf2_t vval = __riscv_vlse32_v_i32mf2_m(m_active, base_vals, byte_stride_vals, vlmax);
        vval = __riscv_vmerge_vvm_i32mf2(vzero32, vval, m_active, vlmax);

        vuint8mf8_t vmask = __riscv_vlse8_v_u8mf8_m(m_active, base_mask, byte_stride_mask, vlmax);
        vmask = __riscv_vmerge_vvm_u8mf8(vzero8, vmask, m_active, vlmax);
        vbool64_t m_keep = __riscv_vmsne_vx_u8mf8_b64(vmask, 0, vlmax);

        vint32mf2_t vjoff = __riscv_vmul_vx_i32mf2(__riscv_vreinterpret_v_u32mf2_i32mf2(vid), stride, vlmax);
        vint32mf2_t vidx = __riscv_vadd_vx_i32mf2(vjoff, idx_base, vlmax);
        vint32mf2_t vidx_p1 = __riscv_vadd_vx_i32mf2(vidx, 1, vlmax);

        vint64m1_t vval64 = __riscv_vsext_vf2_i64m1(vval, vlmax);
        vint64m1_t vidx64 = __riscv_vsext_vf2_i64m1(vidx_p1, vlmax);
        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vval64, vidx64, vlmax);
        vint64m1_t vterm1 = __riscv_vmerge_vvm_i64m1(vzero64, vprod, m_keep, vlmax);

        vbool64_t m_next_valid = __riscv_vmslt_vx_i32mf2_b64(vidx, n - 1, vlmax);
        m_next_valid = __riscv_vmand_mm_b64(m_next_valid, m_active, vlmax);

        vuint8mf8_t vmask_next = __riscv_vlse8_v_u8mf8_m(m_next_valid, base_mask + 1, byte_stride_mask, vlmax);
        vmask_next = __riscv_vmerge_vvm_u8mf8(vzero8, vmask_next, m_next_valid, vlmax);
        vbool64_t m_next = __riscv_vmsne_vx_u8mf8_b64(vmask_next, 0, vlmax);

        vbool64_t m_else = __riscv_vmand_mm_b64(m_next, __riscv_vmnot_m_b64(m_keep, vlmax), vlmax);

        vint32mf2_t vval_next = __riscv_vlse32_v_i32mf2_m(m_next_valid, base_vals + 1, byte_stride_vals, vlmax);
        vval_next = __riscv_vmerge_vvm_i32mf2(vzero32, vval_next, m_next_valid, vlmax);
        vint64m1_t vval_next64 = __riscv_vsext_vf2_i64m1(vval_next, vlmax);
        vint64m1_t vterm2 = __riscv_vmerge_vvm_i64m1(vzero64, vval_next64, m_else, vlmax);

        vsum = __riscv_vadd_vv_i64m1(vsum, vterm1, vlmax);
        vsum = __riscv_vadd_vv_i64m1(vsum, vterm2, vlmax);

        vint64m1_t vkept_inc = __riscv_vmerge_vxm_i64m1(vzero64, 1, m_keep, vlmax);
        vkept = __riscv_vadd_vv_i64m1(vkept, vkept_inc, vlmax);
    }

    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero64, vlmax);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);

    vint64m1_t vkept_red = __riscv_vredsum_vs_i64m1_i64m1(vkept, vzero64, vlmax);
    int kept = (int)__riscv_vmv_x_s_i64m1_i64(vkept_red);

    *reduction = sum;
    return kept;
}
