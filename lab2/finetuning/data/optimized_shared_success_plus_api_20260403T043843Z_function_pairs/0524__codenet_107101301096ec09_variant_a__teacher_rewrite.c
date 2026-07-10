/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0524
 * Dataset record id: teacher::codenet_107101301096ec09_variant_a::grounded_direct_v1
 * sample_id: codenet_107101301096ec09_variant_a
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
int classify_stride_window(const int *input, int *flags, int n, int stride, int pivot)
{
    int i;
    int penalty = 0;

    if (input == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = input[idx];

        if (v > pivot) {
            flags[i] = 1;
            penalty += v - pivot;
        } else if (v < -pivot) {
            flags[i] = -1;
            penalty += (-pivot) - v;
        } else {
            flags[i] = 0;
            penalty += (v >= 0) ? v : -v;
        }
    }

    return penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int classify_stride_window(const int *input, int *flags, int n, int stride, int pivot)
{
    long long penalty = 0;

    if (input == 0 || flags == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int neg_pivot = (pivot == (-2147483647 - 1)) ? pivot : -pivot;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vlse32_v_i32m1(
            input + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vin, pivot, vl);
        vbool32_t mask_not_gt = __riscv_vmnot_m_b32(mask_gt, vl);
        vbool32_t mask_lt_raw = __riscv_vmslt_vx_i32m1_b32(vin, neg_pivot, vl);
        vbool32_t mask_lt = __riscv_vmand_mm_b32(mask_lt_raw, mask_not_gt, vl);

        vint32m1_t vflags = __riscv_vmv_v_x_i32m1(0, vl);
        vflags = __riscv_vmerge_vxm_i32m1(vflags, 1, mask_gt, vl);
        vflags = __riscv_vmerge_vxm_i32m1(vflags, -1, mask_lt, vl);
        __riscv_vse32_v_i32m1(flags + i, vflags, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vin, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vin, vneg, vl);
        vint32m1_t vgt = __riscv_vsub_vx_i32m1(vin, pivot, vl);
        vint32m1_t vlt = __riscv_vadd_vx_i32m1(vneg, neg_pivot, vl);

        vint32m1_t vpen = __riscv_vmerge_vvm_i32m1(vabs, vgt, mask_gt, vl);
        vpen = __riscv_vmerge_vvm_i32m1(vpen, vlt, mask_lt, vl);

        vint64m2_t vpen64 = __riscv_vsext_vf2_i64m2(vpen, vl);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vpen64, vzero, vl);
        long partial = 0;
        __riscv_vse64_v_i64m1(&partial, vsum, 1);
        penalty += (long long)partial;

        i += (int)vl;
    }

    return (int)penalty;
}
