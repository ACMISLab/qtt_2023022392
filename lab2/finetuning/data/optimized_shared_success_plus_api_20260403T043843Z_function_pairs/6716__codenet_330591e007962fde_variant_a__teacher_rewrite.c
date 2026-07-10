/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6716
 * Dataset record id: teacher::codenet_330591e007962fde_variant_a::grounded_direct_v1
 * sample_id: codenet_330591e007962fde_variant_a
 * split: val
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
int reconcile_stride_errors(int *actual, const int *expected, int len, int stride, int step_cap)
{
    int i;
    int total_abs_error = 0;

    if (actual == 0 || expected == 0 || len <= 0 || stride <= 0 || step_cap <= 0) {
        return -1;
    }

    for (i = 0; i < len; ++i) {
        int idx = i * stride;
        int delta = expected[idx] - actual[idx];
        int adjust = delta;

        if (adjust > step_cap) {
            adjust = step_cap;
        } else if (adjust < -step_cap) {
            adjust = -step_cap;
        }

        actual[idx] += adjust;

        if (delta < 0) {
            total_abs_error -= delta;
        } else {
            total_abs_error += delta;
        }
    }

    return total_abs_error;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reconcile_stride_errors(int *actual, const int *expected, int len, int stride, int step_cap) {
    if (actual == 0 || expected == 0 || len <= 0 || stride <= 0 || step_cap <= 0) {
        return -1;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (stride == 1) {
        int i = 0;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

            const int32_t *exp_ptr = (const int32_t *)(const void *)(expected + i);
            int32_t *act_ptr = (int32_t *)(void *)(actual + i);

            const vint32m1_t vexp = __riscv_vle32_v_i32m1(exp_ptr, vl);
            const vint32m1_t vact = __riscv_vle32_v_i32m1(act_ptr, vl);
            const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vexp, vact, vl);

            const vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdelta, 31, vl);
            const vint32m1_t vabs =
                __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vdelta, vsign, vl), vsign, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vabs, vl);

            vint32m1_t vadj = __riscv_vmax_vx_i32m1(vdelta, -step_cap, vl);
            vadj = __riscv_vmin_vx_i32m1(vadj, step_cap, vl);
            const vint32m1_t vnew = __riscv_vadd_vv_i32m1(vact, vadj, vl);
            __riscv_vse32_v_i32m1(act_ptr, vnew, vl);

            i += (int)vl;
        }
    } else {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int i = 0;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

            const ptrdiff_t off = (ptrdiff_t)i * (ptrdiff_t)stride;
            const int32_t *exp_ptr = (const int32_t *)(const void *)(expected + off);
            int32_t *act_ptr = (int32_t *)(void *)(actual + off);

            const vint32m1_t vexp = __riscv_vlse32_v_i32m1(exp_ptr, byte_stride, vl);
            const vint32m1_t vact = __riscv_vlse32_v_i32m1(act_ptr, byte_stride, vl);
            const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vexp, vact, vl);

            const vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdelta, 31, vl);
            const vint32m1_t vabs =
                __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vdelta, vsign, vl), vsign, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vabs, vl);

            vint32m1_t vadj = __riscv_vmax_vx_i32m1(vdelta, -step_cap, vl);
            vadj = __riscv_vmin_vx_i32m1(vadj, step_cap, vl);
            const vint32m1_t vnew = __riscv_vadd_vv_i32m1(vact, vadj, vl);
            __riscv_vsse32_v_i32m1(act_ptr, byte_stride, vnew, vl);

            i += (int)vl;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
