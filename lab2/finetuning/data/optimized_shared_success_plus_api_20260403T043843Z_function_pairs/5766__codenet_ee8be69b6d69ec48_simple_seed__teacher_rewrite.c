/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5766
 * Dataset record id: teacher::codenet_ee8be69b6d69ec48_simple_seed::grounded_direct_v1
 * sample_id: codenet_ee8be69b6d69ec48_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
int simple_seed(const float (*restrict a)[2], int edge0, int edge1)
{
    float max = a[edge0][0];
    double area = 0.0;

    for (int i = edge0; i <= edge1; i++) {
        area += -((double)a[i][0] - (double)max);
        area += -(((double)a[i][1] - (double)a[i][0]) / 2.0);
    }

    return (int)area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const float (*restrict a)[2], int edge0, int edge1)
{
    float max = a[edge0][0];
    double area = 0.0;

    if (edge0 <= edge1) {
        const float *p = &a[edge0][0];
        size_t remaining = (size_t)(edge1 - edge0 + 1) * 2u;
        float half_max = max * 0.5f;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vfloat32m1_t x = __riscv_vle32_v_f32m1(p, vl);

            vfloat32m1_t y = __riscv_vfmul_vf_f32m1(x, -0.5f, vl);
            y = __riscv_vfadd_vf_f32m1(y, half_max, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, y, vl);

            p += vl;
            remaining -= vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float total = 0.0f;
        __riscv_vse32_v_f32m1(&total, red, 1);
        area = (double)total;
    }

    return (int)area;
}
