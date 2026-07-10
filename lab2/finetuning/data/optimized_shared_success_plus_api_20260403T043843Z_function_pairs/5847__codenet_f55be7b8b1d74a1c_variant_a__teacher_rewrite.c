/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5847
 * Dataset record id: teacher::codenet_f55be7b8b1d74a1c_variant_a::grounded_direct_v1
 * sample_id: codenet_f55be7b8b1d74a1c_variant_a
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
int accumulate_stride_profile(const int *input, int *profile, int n, int stride, int gate)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    const int *p = input;
    int running = 0;
    int peak = 0;
    int initialized = 0;

    for (int i = 0; i < n; ++i) {
        int v = *p;
        p += stride;

        if (v >= gate) {
            running += v - gate;
        } else {
            running -= (gate - v + 1) / 2;
        }

        if (!initialized || running > peak) {
            peak = running;
            initialized = 1;
        }

        profile[i] = running;
    }

    for (int i = 1; i < n; ++i) {
        if (profile[i] < profile[i - 1]) {
            profile[i] = profile[i - 1];
        }
    }

    return peak;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stride_profile(const int *input, int *profile, int n, int stride, int gate)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    const int *p = input;
    int running = 0;
    int peak = 0;
    int initialized = 0;

    for (int i = 0; i < n; ++i) {
        int v = *p;
        p += stride;

        if (v >= gate) {
            running += v - gate;
        } else {
            running -= (gate - v + 1) / 2;
        }

        if (!initialized || running > peak) {
            peak = running;
            initialized = 1;
        }

        profile[i] = running;
    }

    if (n <= 1) {
        return peak;
    }

    int carry = profile[0];
    for (int i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(profile + i), vl);

        vint32m1_t shifted1 = __riscv_vslide1up_vx_i32m1(v, (int32_t)carry, vl);
        v = __riscv_vmax_vv_i32m1(v, shifted1, vl);

        vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)INT32_MIN, vl);
        for (size_t offset = 2; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vmin, v, offset, vl);
            v = __riscv_vmax_vv_i32m1(v, shifted, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(profile + i), v, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, vl - 1, vl);
        carry = __riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
    }

    return peak;
}
