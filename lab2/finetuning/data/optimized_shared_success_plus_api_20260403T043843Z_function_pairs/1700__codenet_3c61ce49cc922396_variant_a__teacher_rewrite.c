/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1700
 * Dataset record id: teacher::codenet_3c61ce49cc922396_variant_a::grounded_direct_v1
 * sample_id: codenet_3c61ce49cc922396_variant_a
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
long long reduce_strided_conditional(const int *arr, int n, int stride, int limit, int *mark) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long sum = 0;
    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);
        long long contrib = (long long)v * (long long)v * (long long)stride;

        if (v > limit) {
            sum += contrib;
            if (mark != 0) {
                *(mark + i) = 1;
            }
        } else {
            sum += contrib - (long long)(limit - v);
            if (mark != 0) {
                *(mark + i) = 0;
            }
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_conditional(const int *arr, int n, int stride, int limit, int *mark)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        const int remaining = (n - 1 - i) / stride + 1;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        const vint32m1_t v32 = __riscv_vlse32_v_i32m1((const int32_t *)(arr + i), byte_stride, vl);
        const vbool32_t gt_mask = __riscv_vmsgt_vx_i32m1_b32(v32, limit, vl);

        if (mark != 0) {
            const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vmark = __riscv_vmerge_vxm_i32m1(vzero32, 1, gt_mask, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(mark + i), byte_stride, vmark, vl);
        }

        const vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
        const vint64m2_t sq64 = __riscv_vmul_vv_i64m2(v64, v64, vl);
        const vint64m2_t contrib = __riscv_vmul_vx_i64m2(sq64, (int64_t)stride, vl);

        const vint32m1_t lim_minus_v32 = __riscv_vrsub_vx_i32m1(v32, limit, vl);
        vint64m2_t penalty = __riscv_vwadd_vx_i64m2(lim_minus_v32, 0, vl);
        const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        penalty = __riscv_vmerge_vvm_i64m2(penalty, vzero64, gt_mask, vl);

        const vint64m2_t term = __riscv_vsub_vv_i64m2(contrib, penalty, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, term, vl);

        i += (int)vl * stride;
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);

    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vred, 1);
    return (long long)out[0];
}
