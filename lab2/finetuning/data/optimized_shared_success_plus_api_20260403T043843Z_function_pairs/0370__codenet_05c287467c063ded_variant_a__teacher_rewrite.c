/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0370
 * Dataset record id: teacher::codenet_05c287467c063ded_variant_a::grounded_direct_v1
 * sample_id: codenet_05c287467c063ded_variant_a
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
long long integrate_stride_conditional(const int *values, int length, int step, int threshold) {
    if (values == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    long long total = 0;
    for (int i = step; i < length; i += step) {
        int prev = *(values + i - step);
        int curr = *(values + i);
        int contribution = (prev + curr) * step;

        if (curr < threshold) {
            contribution -= (threshold - curr) * (step + 1);
        }

        total += contribution;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long integrate_stride_conditional(const int *values, int length, int step, int threshold)
{
    if (values == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    long long total = 0;
    int i = step;

    while (i < length) {
        int remaining = ((length - 1) - i) / step + 1;
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        const int *prevp = values + i - step;
        const int *currp = values + i;

        vint32mf2_t vprev32 = __riscv_vlse32_v_i32mf2((const int32_t *)prevp, byte_stride, vl);
        vint32mf2_t vcurr32 = __riscv_vlse32_v_i32mf2((const int32_t *)currp, byte_stride, vl);
        vint64m1_t vprev = __riscv_vsext_vf2_i64m1(vprev32, vl);
        vint64m1_t vcurr = __riscv_vsext_vf2_i64m1(vcurr32, vl);

        vint64m1_t vsum = __riscv_vadd_vv_i64m1(vprev, vcurr, vl);
        vint64m1_t vbase = __riscv_vmul_vx_i64m1(vsum, (long long)step, vl);

        vbool64_t mlt = __riscv_vmslt_vx_i64m1_b64(vcurr, (long long)threshold, vl);
        vint64m1_t vdiff = __riscv_vsub_vx_i64m1(vcurr, (long long)threshold, vl);
        vint64m1_t vadj = __riscv_vmul_vx_i64m1(vdiff, (long long)(step + 1), vl);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        vadj = __riscv_vmerge_vvm_i64m1(vadj, vzero, mlt, vl);

        vint64m1_t vcontrib = __riscv_vadd_vv_i64m1(vbase, vadj, vl);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vcontrib, vzero, vl);
        int64_t chunk_sum[1];
        __riscv_vse64_v_i64m1(chunk_sum, vred, 1);
        total += (long long)chunk_sum[0];

        i += (int)vl * step;
    }

    return total;
}
