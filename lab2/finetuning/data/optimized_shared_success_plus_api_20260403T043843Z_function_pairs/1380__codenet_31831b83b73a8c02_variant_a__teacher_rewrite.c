/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1380
 * Dataset record id: teacher::codenet_31831b83b73a8c02_variant_a::grounded_direct_v1
 * sample_id: codenet_31831b83b73a8c02_variant_a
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
int rebalance_edge_pairs(int *x, int n, int stride, int deadband)
{
    if (x == 0 || n <= 1) return 0;
    if (stride < 1) stride = 1;
    if (deadband < 0) deadband = -deadband;

    int moved = 0;
    for (int left = 0; left < n; left += stride) {
        int right = n - 1 - left;
        if (right <= left) break;

        int lv = x[left];
        int rv = x[right];
        int diff = lv - rv;

        if (diff > deadband) {
            int delta = (diff - deadband + 1) / 2;
            x[left] = lv - delta;
            x[right] = rv + delta;
            moved += delta;
        } else if (diff < -deadband) {
            int delta = (-diff - deadband + 1) / 2;
            x[left] = lv + delta;
            x[right] = rv - delta;
            moved += delta;
        } else {
            moved += (diff >= 0) ? diff : -diff;
        }
    }

    return moved;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_edge_pairs(int *x, int n, int stride, int deadband)
{
    if (x == 0 || n <= 1) return 0;
    if (stride < 1) stride = 1;
    if (deadband < 0) deadband = -deadband;

    long long denom = (long long)stride * 2LL;
    int pairs = (int)(((long long)(n - 2) / denom) + 1LL);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < pairs; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - i));

        long long left_off = (long long)i * (long long)stride;
        long long right_off = (long long)(n - 1) - left_off;

        const int32_t *left_base = (const int32_t *)(x + left_off);
        const int32_t *right_base = (const int32_t *)(x + right_off);

        vint32m1_t lv_vec = __riscv_vlse32_v_i32m1(left_base, byte_stride, vl);
        vint32m1_t rv_vec = __riscv_vlse32_v_i32m1(right_base, -byte_stride, vl);

        vint32m1_t diff = __riscv_vsub_vv_i32m1(lv_vec, rv_vec, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(diff, deadband, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, -deadband, vl);

        vbool32_t mdiff_neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
        vint32m1_t absdiff = __riscv_vmerge_vvm_i32m1(diff, __riscv_vneg_v_i32m1(diff, vl), mdiff_neg, vl);

        vint32m1_t delta_pos = __riscv_vsub_vx_i32m1(diff, deadband, vl);
        delta_pos = __riscv_vadd_vx_i32m1(delta_pos, 1, vl);
        delta_pos = __riscv_vsra_vx_i32m1(delta_pos, 1, vl);

        vint32m1_t delta_neg = __riscv_vneg_v_i32m1(diff, vl);
        delta_neg = __riscv_vsub_vx_i32m1(delta_neg, deadband, vl);
        delta_neg = __riscv_vadd_vx_i32m1(delta_neg, 1, vl);
        delta_neg = __riscv_vsra_vx_i32m1(delta_neg, 1, vl);

        vint32m1_t contrib = absdiff;
        contrib = __riscv_vmerge_vvm_i32m1(contrib, delta_pos, mpos, vl);
        contrib = __riscv_vmerge_vvm_i32m1(contrib, delta_neg, mneg, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

        vint32m1_t lv_pos = __riscv_vsub_vv_i32m1(lv_vec, delta_pos, vl);
        vint32m1_t rv_pos = __riscv_vadd_vv_i32m1(rv_vec, delta_pos, vl);
        vint32m1_t lv_neg = __riscv_vadd_vv_i32m1(lv_vec, delta_neg, vl);
        vint32m1_t rv_neg = __riscv_vsub_vv_i32m1(rv_vec, delta_neg, vl);

        lv_vec = __riscv_vmerge_vvm_i32m1(lv_vec, lv_pos, mpos, vl);
        rv_vec = __riscv_vmerge_vvm_i32m1(rv_vec, rv_pos, mpos, vl);
        lv_vec = __riscv_vmerge_vvm_i32m1(lv_vec, lv_neg, mneg, vl);
        rv_vec = __riscv_vmerge_vvm_i32m1(rv_vec, rv_neg, mneg, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(x + left_off), byte_stride, lv_vec, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(x + right_off), -byte_stride, rv_vec, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
