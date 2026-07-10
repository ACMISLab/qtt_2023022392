/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6396
 * Dataset record id: teacher::codenet_a98fc3027d71c74d_variant_a::skeleton_first_v1
 * sample_id: codenet_a98fc3027d71c74d_variant_a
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
int clamp_stride_signal(int *arr, int n, int stride, int threshold)
{
    int base, i;
    int correction = 0;
    int sum = 0;

    if (arr == 0 || n <= 0)
        return 0;
    if (stride <= 0)
        stride = 1;
    if (threshold < 0)
        threshold = -threshold;

    for (base = 0; base < stride && base < n; ++base) {
        int prev = arr[base];
        sum += prev;

        for (i = base + stride; i < n; i += stride) {
            int cur = arr[i];
            int delta = cur - prev;

            if (delta > threshold) {
                cur = prev + threshold;
                arr[i] = cur;
                correction += delta - threshold;
            } else if (delta < -threshold) {
                cur = prev - threshold;
                arr[i] = cur;
                correction += (-threshold) - delta;
            }

            prev = cur;
            sum += cur;
        }
    }

    return sum - correction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clamp_stride_signal(int *arr, int n, int stride, int threshold)
{
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (threshold < 0) threshold = -threshold;

    int base_end = stride < n ? stride : n;
    if (base_end <= 0) return 0;

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vcorr_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t base = 0; base < (size_t)base_end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)base_end - base);

        vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(arr + base), vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, __riscv_vsext_vf2_i64m2(vprev, vl), vl);

        size_t active_vl = vl;
        for (size_t step = (size_t)stride; step && (base + step) < (size_t)n; step += (size_t)stride) {
            size_t avail = (size_t)n - (base + step);
            if (avail < active_vl) active_vl = avail;
            if (active_vl == 0) break;

            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(arr + base + step), active_vl);
            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vcur, vprev, active_vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, active_vl);
            vint32m1_t vnegdelta = __riscv_vneg_v_i32m1(vdelta, active_vl);
            vint32m1_t vabsdelta = __riscv_vmerge_vvm_i32m1(vdelta, vnegdelta, mneg, active_vl);

            vbool32_t mexceed = __riscv_vmsgt_vx_i32m1_b32(vabsdelta, threshold, active_vl);
            vint32m1_t vabs_minus_th = __riscv_vsub_vx_i32m1(vabsdelta, threshold, active_vl);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, active_vl);
            vint32m1_t vcorr_add32 = __riscv_vmerge_vvm_i32m1(vzero32, vabs_minus_th, mexceed, active_vl);
            vcorr_acc = __riscv_vadd_vv_i64m2(vcorr_acc, __riscv_vsext_vf2_i64m2(vcorr_add32, active_vl), active_vl);

            vint32m1_t vlim = __riscv_vmerge_vxm_i32m1(
                __riscv_vmv_v_x_i32m1(threshold, active_vl), -threshold, mneg, active_vl);
            vint32m1_t vdelta_lim = __riscv_vmerge_vvm_i32m1(vdelta, vlim, mexceed, active_vl);
            vint32m1_t vout = __riscv_vadd_vv_i32m1(vprev, vdelta_lim, active_vl);

            __riscv_vse32_v_i32m1((int32_t *)(arr + base + step), vout, active_vl);
            vprev = vout;
            vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, __riscv_vsext_vf2_i64m2(vout, active_vl), active_vl);
        }

        base += vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64, vlmax);
    vint64m1_t vcorr = __riscv_vredsum_vs_i64m2_i64m1(vcorr_acc, vzero64, vlmax);

    int64_t sum = 0;
    int64_t corr = 0;
    __riscv_vse64_v_i64m1(&sum, vsum, 1);
    __riscv_vse64_v_i64m1(&corr, vcorr, 1);
    return (int)(sum - corr);
}
