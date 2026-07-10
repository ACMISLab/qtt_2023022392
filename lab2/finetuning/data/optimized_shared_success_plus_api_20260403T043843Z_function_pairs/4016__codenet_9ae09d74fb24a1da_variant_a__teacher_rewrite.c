/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4016
 * Dataset record id: teacher::codenet_9ae09d74fb24a1da_variant_a::grounded_direct_v1
 * sample_id: codenet_9ae09d74fb24a1da_variant_a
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
int accumulate_strided_window(const int *x, int n, int anchor, int stride, int upper, int floor_value) {
    if (x == 0 || n <= 0 || stride <= 0 || upper <= 0) {
        return 0;
    }

    int sum = 0;
    int idx = anchor;
    for (int i = 0; i < upper; ++i) {
        if (idx >= 0 && idx < n) {
            int v = x[idx];
            if (v < floor_value) {
                sum += floor_value * stride;
            } else {
                sum += v * stride;
            }
        }
        idx -= stride;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_window(const int *x, int n, int anchor, int stride, int upper, int floor_value) {
    if (x == 0 || n <= 0 || stride <= 0 || upper <= 0) {
        return 0;
    }

    if (anchor < 0) {
        return 0;
    }

    long long a = (long long)anchor - ((long long)n - 1);
    long long b = (long long)stride;
    long long i_enter_ll = (a >= 0) ? ((a + b - 1) / b) : (a / b);
    int i_enter = (int)i_enter_ll;
    if (i_enter < 0) {
        i_enter = 0;
    }

    int i_exit = anchor / stride;
    if (i_exit >= upper) {
        i_exit = upper - 1;
    }

    if (i_enter > i_exit) {
        return 0;
    }

    int count = i_exit - i_enter + 1;
    int idx_start = anchor - i_enter * stride;

    const int *base = x + idx_start;
    ptrdiff_t byte_stride = -(ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    vint32m1_t vacc = vzero;

    for (int i = 0; i < count; i += (int)vl) {
        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vind, (uint32_t)count, vl);

        const int *ptr = (const int *)((const char *)base + (ptrdiff_t)i * byte_stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)ptr, byte_stride, vl);

        v = __riscv_vmax_vx_i32m1(v, floor_value, vl);
        v = __riscv_vmul_vx_i32m1(v, stride, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, v, vl);
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
