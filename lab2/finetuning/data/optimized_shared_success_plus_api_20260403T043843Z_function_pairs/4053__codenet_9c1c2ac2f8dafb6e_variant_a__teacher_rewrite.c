/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4053
 * Dataset record id: teacher::codenet_9c1c2ac2f8dafb6e_variant_a::grounded_direct_v1
 * sample_id: codenet_9c1c2ac2f8dafb6e_variant_a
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
long long smooth_stride_monotonic(int *arr, int n, int stride, int max_step) {
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }
    if (max_step < 0) {
        max_step = 0;
    }

    long long reduction = 0;
    int updates = 0;

    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int prev = arr[offset];
        reduction += (long long)prev * (offset + 1);

        for (int i = offset + stride; i < n; i += stride) {
            int *p = arr + i;
            int cur = *p;

            if (cur < prev) {
                cur = prev;
                ++updates;
            } else if (cur - prev > max_step) {
                cur = prev + max_step;
                ++updates;
            }

            *p = cur;
            prev = cur;
            reduction += (long long)cur * (i + 1);
        }
    }

    return reduction - updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long smooth_stride_monotonic(int *arr, int n, int stride, int max_step)
{
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }
    if (max_step < 0) {
        max_step = 0;
    }

    const int limit = (stride < n) ? stride : n;

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid_u32 = __riscv_vid_v_u32m1(vl);
    vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid_u32);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    const vint32m1_t vmaxstep = __riscv_vmv_v_x_i32m1(max_step, vl);

    vint32m1_t v_updates = vzero;
    vint64m2_t v_sum = __riscv_vmv_v_x_i64m2(0, vl);

    for (int offset = 0; offset < limit; offset += (int)vl) {
        const unsigned rem_offsets = (unsigned)(limit - offset);
        vbool32_t m_offsets = __riscv_vmsltu_vx_u32m1_b32(vid_u32, rem_offsets, vl);

        vint32m1_t vprev = __riscv_vle32_v_i32m1_m(m_offsets, arr + offset, vl);
        vint32m1_t w0 = __riscv_vadd_vx_i32m1(vid_i32, offset + 1, vl);
        vint32m1_t vprev_act = __riscv_vmerge_vvm_i32m1(vzero, vprev, m_offsets, vl);
        v_sum = __riscv_vwmacc_vv_i64m2(v_sum, vprev_act, w0, vl);

        for (int base = offset + stride; base < n; base += stride) {
            const unsigned rem = (unsigned)(n - base);
            vbool32_t m_block = __riscv_vmsltu_vx_u32m1_b32(vid_u32, rem, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_offsets, m_block, vl);

            vint32m1_t vcur = __riscv_vle32_v_i32m1_m(m, arr + base, vl);
            vbool32_t m_lt = __riscv_vmand_mm_b32(m, __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl), vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vbool32_t m_gt = __riscv_vmand_mm_b32(m, __riscv_vmslt_vv_i32m1_b32(vmaxstep, vdiff, vl), vl);

            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vcur, vprev, m_lt, vl);
            vint32m1_t vlimit = __riscv_vadd_vx_i32m1(vprev, max_step, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vlimit, m_gt, vl);

            __riscv_vse32_v_i32m1_m(m, arr + base, vout, vl);
            vprev = __riscv_vmerge_vvm_i32m1(vprev, vout, m, vl);

            vbool32_t m_upd = __riscv_vmor_mm_b32(m_lt, m_gt, vl);
            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m_upd, vl);
            v_updates = __riscv_vadd_vv_i32m1(v_updates, vinc, vl);

            vint32m1_t w = __riscv_vadd_vx_i32m1(vid_i32, base + 1, vl);
            vint32m1_t vout_act = __riscv_vmerge_vvm_i32m1(vzero, vout, m, vl);
            v_sum = __riscv_vwmacc_vv_i64m2(v_sum, vout_act, w, vl);
        }
    }

    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(v_sum, __riscv_vmv_v_x_i64m1(0, vl), vl);
    long long reduction = __riscv_vmv_x_s_i64m1_i64(vsum_red);

    vint32m1_t vupd_red = __riscv_vredsum_vs_i32m1_i32m1(v_updates, vzero, vl);
    int updates = __riscv_vmv_x_s_i32m1_i32(vupd_red);

    return reduction - (long long)updates;
}
