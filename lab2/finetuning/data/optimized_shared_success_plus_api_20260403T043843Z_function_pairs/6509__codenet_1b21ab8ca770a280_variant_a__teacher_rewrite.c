/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6509
 * Dataset record id: teacher::codenet_1b21ab8ca770a280_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1b21ab8ca770a280_variant_a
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
int fuse_stride_and_select(const int *input, int *output, int n, int stride, int threshold, long long *sum_selected)
{
    if (sum_selected) {
        *sum_selected = 0;
    }
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    long long sum = 0;
    int best_idx = 0;
    int best_val = 0;

    for (int i = 0; i < n; ++i) {
        const int *p = input + i;
        int base = *p;
        int lookahead = (i + stride < n) ? *(p + stride) : base;
        int mixed = base + (lookahead - base) / 4;

        if (mixed >= threshold) {
            output[i] = mixed;
            sum += mixed;
        } else {
            output[i] = threshold - (threshold - mixed) / 2;
        }

        if (i == 0 || output[i] > best_val || (output[i] == best_val && i < best_idx)) {
            best_val = output[i];
            best_idx = i;
        }
    }

    if (sum_selected) {
        *sum_selected = sum;
    }
    return best_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_stride_and_select(const int *input, int *output, int n, int stride, int threshold, long long *sum_selected)
{
    if (sum_selected) {
        *sum_selected = 0;
    }
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vbest_val = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);
    vint32m1_t vbest_idx = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

    int i = 0;
    int n_vec = n - stride;
    if (n_vec < 0) {
        n_vec = 0;
    }

    while (i < n_vec) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n_vec - i));
        const vint32m1_t vth = __riscv_vmv_v_x_i32m1(threshold, vl);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vbase = __riscv_vle32_v_i32m1(input + i, vl);
        vint32m1_t vlook = __riscv_vle32_v_i32m1(input + i + stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vlook, vbase, vl);
        vint32m1_t vq = __riscv_vdiv_vx_i32m1(vdiff, 4, vl);
        vint32m1_t vmixed = __riscv_vadd_vv_i32m1(vbase, vq, vl);

        vbool32_t m_sel = __riscv_vmsge_vv_i32m1_b32(vmixed, vth, vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vth, vmixed, vl);
        vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vdelta, 2, vl);
        vint32m1_t vout_else = __riscv_vsub_vv_i32m1(vth, vhalf, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vout_else, vmixed, m_sel, vl);
        __riscv_vse32_v_i32m1(output + i, vout, vl);

        vint32m1_t vcontrib32 = __riscv_vmerge_vvm_i32m1(vzero32, vmixed, m_sel, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(vcontrib32, vl), vl);

        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid, i, vl);

        vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vout, vbest_val, vl);
        vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vout, vbest_val, vl);
        vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vidx, vbest_idx, vl);
        vbool32_t m_upd = __riscv_vmor_mm_b32(m_gt, __riscv_vmand_mm_b32(m_eq, m_lt, vl), vl);
        vbest_val = __riscv_vmerge_vvm_i32m1(vbest_val, vout, m_upd, vl);
        vbest_idx = __riscv_vmerge_vvm_i32m1(vbest_idx, vidx, m_upd, vl);

        i += (int)vl;
    }

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const vint32m1_t vth = __riscv_vmv_v_x_i32m1(threshold, vl);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vmixed = __riscv_vle32_v_i32m1(input + i, vl);
        vbool32_t m_sel = __riscv_vmsge_vv_i32m1_b32(vmixed, vth, vl);

        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vth, vmixed, vl);
        vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vdelta, 2, vl);
        vint32m1_t vout_else = __riscv_vsub_vv_i32m1(vth, vhalf, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vout_else, vmixed, m_sel, vl);
        __riscv_vse32_v_i32m1(output + i, vout, vl);

        vint32m1_t vcontrib32 = __riscv_vmerge_vvm_i32m1(vzero32, vmixed, m_sel, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(vcontrib32, vl), vl);

        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid, i, vl);

        vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vout, vbest_val, vl);
        vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vout, vbest_val, vl);
        vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vidx, vbest_idx, vl);
        vbool32_t m_upd = __riscv_vmor_mm_b32(m_gt, __riscv_vmand_mm_b32(m_eq, m_lt, vl), vl);
        vbest_val = __riscv_vmerge_vvm_i32m1(vbest_val, vout, m_upd, vl);
        vbest_idx = __riscv_vmerge_vvm_i32m1(vbest_idx, vidx, m_upd, vl);

        i += (int)vl;
    }

    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
    if (sum_selected) {
        *sum_selected = sum;
    }

    const int best_val = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredmax_vs_i32m1_i32m1(vbest_val, __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax), vlmax));
    const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vbest_val, best_val, vlmax);
    const vint32m1_t vbig = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
    const vint32m1_t idx_sel = __riscv_vmerge_vvm_i32m1(vbig, vbest_idx, m_eq, vlmax);
    const int best_idx = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(idx_sel, vbig, vlmax));
    return best_idx;
}
