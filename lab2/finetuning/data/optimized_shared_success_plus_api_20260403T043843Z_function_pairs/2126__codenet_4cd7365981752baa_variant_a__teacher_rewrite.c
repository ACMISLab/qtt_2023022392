/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2126
 * Dataset record id: teacher::codenet_4cd7365981752baa_variant_a::grounded_direct_v1
 * sample_id: codenet_4cd7365981752baa_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
int select_pivot_and_rebalance(float *arr, int count, int stride) {
    if (arr == 0 || count <= 0 || stride <= 0) {
        return -1;
    }

    int pivot = 0;
    int pivot_pos = 0;
    float max_abs = arr[0] < 0.0f ? -arr[0] : arr[0];

    for (int i = 1, pos = stride; i < count; ++i, pos += stride) {
        float v = arr[pos];
        float a = v < 0.0f ? -v : v;
        if (a > max_abs) {
            max_abs = a;
            pivot = i;
            pivot_pos = pos;
        }
    }

    if (max_abs == 0.0f) {
        return pivot;
    }

    float pivot_value = arr[pivot_pos];
    float redistributed = 0.0f;

    for (int i = 0, pos = 0; i < count; ++i, pos += stride) {
        if (i == pivot) {
            continue;
        }

        float v = arr[pos];
        float a = v < 0.0f ? -v : v;

        if (a * 3.0f < max_abs) {
            redistributed += v;
            arr[pos] = 0.0f;
        } else {
            arr[pos] = v - 0.2f * pivot_value;
        }
    }

    arr[pivot_pos] = pivot_value + redistributed;
    return pivot;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_pivot_and_rebalance(float *arr, int count, int stride)
{
    if (arr == 0 || count <= 0 || stride <= 0) {
        return -1;
    }

    int pivot = 0;
    int pivot_pos = 0;
    float max_abs = arr[0] < 0.0f ? -arr[0] : arr[0];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    for (int i = 1, pos = stride; i < count; ++i, pos += stride) {
        float v = arr[pos];
        float a = v < 0.0f ? -v : v;
        if (a > max_abs) {
            max_abs = a;
            pivot = i;
            pivot_pos = pos;
        }
    }

    if (max_abs == 0.0f) {
        return pivot;
    }

    float pivot_value = arr[pivot_pos];
    float delta = -0.2f * pivot_value;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    {
        int i = 0;
        int end = pivot;
        while (i < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));
            float *base = arr + (ptrdiff_t)i * stride;
            vfloat32m1_t v = __riscv_vlse32_v_f32m1(base, byte_stride, vl);

            vfloat32m1_t out = __riscv_vfadd_vf_f32m1(v, delta, vl);
            __riscv_vsse32_v_f32m1(base, byte_stride, out, vl);

            vfloat32m1_t vabs = __riscv_vfsgnjx_vv_f32m1(v, v, vl);
            vfloat32m1_t a3 = __riscv_vfmul_vf_f32m1(vabs, 3.0f, vl);
            vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(max_abs, vl);
            vbool32_t m_small = __riscv_vmflt_vv_f32m1_b32(a3, vmax, vl);

            v_sum = __riscv_vfadd_vv_f32m1_m(m_small, v_sum, v, vl);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vsse32_v_f32m1_m(m_small, base, byte_stride, vzero, vl);

            i += (int)vl;
        }
    }

    {
        int i = pivot + 1;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            float *base = arr + (ptrdiff_t)i * stride;
            vfloat32m1_t v = __riscv_vlse32_v_f32m1(base, byte_stride, vl);

            vfloat32m1_t out = __riscv_vfadd_vf_f32m1(v, delta, vl);
            __riscv_vsse32_v_f32m1(base, byte_stride, out, vl);

            vfloat32m1_t vabs = __riscv_vfsgnjx_vv_f32m1(v, v, vl);
            vfloat32m1_t a3 = __riscv_vfmul_vf_f32m1(vabs, 3.0f, vl);
            vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(max_abs, vl);
            vbool32_t m_small = __riscv_vmflt_vv_f32m1_b32(a3, vmax, vl);

            v_sum = __riscv_vfadd_vv_f32m1_m(m_small, v_sum, v, vl);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vsse32_v_f32m1_m(m_small, base, byte_stride, vzero, vl);

            i += (int)vl;
        }
    }

    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(v_sum, v0, vlmax);
    float redistributed = __riscv_vfmv_f_s_f32m1_f32(red);

    arr[pivot_pos] = pivot_value + redistributed;
    return pivot;
}
