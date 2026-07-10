/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4160
 * Dataset record id: teacher::codenet_a0052605c639c28c_variant_a::grounded_direct_v1
 * sample_id: codenet_a0052605c639c28c_variant_a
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
int convex_contains_point_strided(const float *xy, int n, int stride, float px, float py, float *nonnegative_cross_sum) {
    if (!xy || n < 3 || stride < 2) {
        if (nonnegative_cross_sum) {
            *nonnegative_cross_sum = 0.0f;
        }
        return 0;
    }

    float sum = 0.0f;
    int has_negative = 0;

    for (int i = 0; i < n; ++i) {
        int j = i + 1;
        if (j == n) {
            j = 0;
        }

        const float *a = xy + i * stride;
        const float *b = xy + j * stride;

        float ex = b[0] - a[0];
        float ey = b[1] - a[1];
        float rx = px - a[0];
        float ry = py - a[1];
        float cross = ex * ry - ey * rx;

        if (cross < 0.0f) {
            has_negative = 1;
        } else {
            sum += cross;
        }
    }

    if (nonnegative_cross_sum) {
        *nonnegative_cross_sum = sum;
    }

    return has_negative ? 0 : 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int convex_contains_point_strided(const float *xy, int n, int stride, float px, float py, float *nonnegative_cross_sum)
{
    if (!xy || n < 3 || stride < 2) {
        if (nonnegative_cross_sum) {
            *nonnegative_cross_sum = 0.0f;
        }
        return 0;
    }

    float sum = 0.0f;
    int has_negative = 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    const int count = n - 1;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vfloat32m1_t sumv = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vbool32_t neg_any = __riscv_vmclr_m_b32(vlmax);

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const float *a_base = xy + (ptrdiff_t)i * stride;
        const float *b_base = a_base + stride;

        vfloat32m1_t ax = __riscv_vlse32_v_f32m1(a_base, byte_stride, vl);
        vfloat32m1_t ay = __riscv_vlse32_v_f32m1(a_base + 1, byte_stride, vl);
        vfloat32m1_t bx = __riscv_vlse32_v_f32m1(b_base, byte_stride, vl);
        vfloat32m1_t by = __riscv_vlse32_v_f32m1(b_base + 1, byte_stride, vl);

        vfloat32m1_t ex = __riscv_vfsub_vv_f32m1(bx, ax, vl);
        vfloat32m1_t ey = __riscv_vfsub_vv_f32m1(by, ay, vl);

        vfloat32m1_t rx = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(ax, -1.0f, vl), px, vl);
        vfloat32m1_t ry = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(ay, -1.0f, vl), py, vl);

        vfloat32m1_t cross = __riscv_vfsub_vv_f32m1(__riscv_vfmul_vv_f32m1(ex, ry, vl),
                                                    __riscv_vfmul_vv_f32m1(ey, rx, vl), vl);

        vbool32_t neg = __riscv_vmflt_vf_f32m1_b32(cross, 0.0f, vl);
        neg_any = __riscv_vmor_mm_b32(neg_any, neg, vl);

        vfloat32m1_t addv = __riscv_vmerge_vvm_f32m1(vzero, cross, __riscv_vmnot_m_b32(neg, vl), vl);
        sumv = __riscv_vfadd_vv_f32m1(sumv, addv, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(sumv, vzero, vlmax);
    __riscv_vse32_v_f32m1(&sum, red, (size_t)1);
    has_negative = (__riscv_vcpop_m_b32(neg_any, vlmax) != 0);

    {
        const float *a = xy + (ptrdiff_t)(n - 1) * stride;
        const float *b = xy;

        float ex = b[0] - a[0];
        float ey = b[1] - a[1];
        float rx = px - a[0];
        float ry = py - a[1];
        float cross = ex * ry - ey * rx;

        if (cross < 0.0f) {
            has_negative = 1;
        } else {
            sum += cross;
        }
    }

    if (nonnegative_cross_sum) {
        *nonnegative_cross_sum = sum;
    }

    return has_negative ? 0 : 1;
}
