/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1455
 * Dataset record id: teacher::codenet_34bf320acd89e860_variant_a::grounded_direct_v1
 * sample_id: codenet_34bf320acd89e860_variant_a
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
int smooth_and_check_nondecreasing(int *data, int n, int stride, int max_passes, int clamp_abs)
{
    if (data == 0 || n <= 0 || stride <= 0 || max_passes <= 0) return 0;
    if (clamp_abs < 0) clamp_abs = -clamp_abs;

    for (int pass = 0; pass < max_passes; ++pass) {
        int ordered = 1;
        int sum = 0;

        for (int i = 0; i < n; ++i) {
            int *cur = data + i * stride;

            if (*cur > clamp_abs) *cur = clamp_abs;
            else if (*cur < -clamp_abs) *cur = -clamp_abs;

            sum += *cur;
        }

        for (int j = 1; j < n; ++j) {
            int *left = data + (j - 1) * stride;
            int *right = data + j * stride;
            if (*left > *right) {
                int delta = (*left - *right + 1) / 2;
                *left -= delta;
                *right += delta;
                ordered = 0;
                break;
            }
        }

        if (ordered) return sum;
    }

    int final_sum = 0;
    for (int k = 0; k < n; ++k) final_sum += *(data + k * stride);
    return -final_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_and_check_nondecreasing(int *data, int n, int stride, int max_passes, int clamp_abs)
{
    if (data == 0 || n <= 0 || stride <= 0 || max_passes <= 0) return 0;
    if (clamp_abs < 0) clamp_abs = -clamp_abs;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int pass = 0; pass < max_passes; ++pass) {
        int ordered = 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            int32_t *base = (int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);

            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            v = __riscv_vmin_vx_i32m1(v, clamp_abs, vl);
            v = __riscv_vmax_vx_i32m1(v, -clamp_abs, vl);

            __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        size_t vlr = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlr);
        int sum = (int)__riscv_vmv_x_s_i32m1_i32(red);

        int *left = data;
        int *right = data + stride;
        for (int j = 1; j < n; ++j) {
            int lv = *left;
            int rv = *right;
            if (lv > rv) {
                int delta = (lv - rv + 1) / 2;
                *left = lv - delta;
                *right = rv + delta;
                ordered = 0;
                break;
            }
            left = right;
            right += stride;
        }

        if (ordered) return sum;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int k = 0; k < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)k * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        k += (int)vl;
    }
    size_t vlr = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlr);
    int final_sum = (int)__riscv_vmv_x_s_i32m1_i32(red);
    return -final_sum;
}
