/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0407
 * Dataset record id: teacher::codenet_0882929c6a45da7e_variant_a::grounded_direct_v1
 * sample_id: codenet_0882929c6a45da7e_variant_a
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
int stride_window_adjust_sum(int *arr, const int *delta, int n, int start, int step, int lower, int upper) {
    int total = 0;
    if (arr == 0 || delta == 0 || n <= 0 || step <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }

    for (int j = start; j < n; j += step) {
        int v = arr[j] + delta[j];
        if (v < lower) {
            v = lower + (lower - v) / 3;
        } else if (v > upper) {
            v = upper - (v - upper) / 2;
        }
        arr[j] = v;
        total += v;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_window_adjust_sum(int *arr, const int *delta, int n, int start, int step, int lower, int upper)
{
    int total = 0;
    if (arr == 0 || delta == 0 || n <= 0 || step <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }

    int rem = n - start;
    if (rem <= 0) {
        return 0;
    }

    int count = rem / step + ((rem % step) != 0);
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *arr_base = arr + start + i * step;
        const int *delta_base = delta + start + i * step;

        vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)arr_base, byte_stride, vl);
        vint32m1_t vd = __riscv_vlse32_v_i32m1((const int32_t *)delta_base, byte_stride, vl);
        vint32m1_t vv = __riscv_vadd_vv_i32m1(va, vd, vl);

        vbool32_t mlow = __riscv_vmslt_vx_i32m1_b32(vv, lower, vl);
        vbool32_t mhigh = __riscv_vmsgt_vx_i32m1_b32(vv, upper, vl);

        vint32m1_t diff_low = __riscv_vrsub_vx_i32m1(vv, lower, vl);
        vuint32m1_t diff_u = __riscv_vreinterpret_v_i32m1_u32m1(diff_low);
        vuint32m1_t mul_hi = __riscv_vmulhu_vx_u32m1(diff_u, 0xAAAAAAABu, vl);
        vuint32m1_t q_low_u = __riscv_vsrl_vx_u32m1(mul_hi, 1, vl);
        vint32m1_t q_low = __riscv_vreinterpret_v_u32m1_i32m1(q_low_u);
        vint32m1_t vlow = __riscv_vadd_vx_i32m1(q_low, lower, vl);

        vint32m1_t diff_high = __riscv_vsub_vx_i32m1(vv, upper, vl);
        vint32m1_t q_high = __riscv_vsra_vx_i32m1(diff_high, 1, vl);
        vint32m1_t vhigh = __riscv_vrsub_vx_i32m1(q_high, upper, vl);

        vint32m1_t out = vv;
        out = __riscv_vmerge_vvm_i32m1(out, vlow, mlow, vl);
        out = __riscv_vmerge_vvm_i32m1(out, vhigh, mhigh, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(arr + start + i * step), byte_stride, out, vl);

        vint32m1_t vs0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(out, vs0, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vsum);

        i += (int)vl;
    }

    return total;
}
