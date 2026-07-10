/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3921
 * Dataset record id: teacher::codenet_95e5edfb9bb55cdb_simple_seed::grounded_direct_v1
 * sample_id: codenet_95e5edfb9bb55cdb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
float rvv_simple_seed_fp_v1(const float *restrict xs, const float *restrict ys, int m, float ans)
{
    double x = 0.0, y = 0.0;
    for (int i = 0; i < m; ++i) {
        x += (double)xs[i];
        y += (double)ys[i];
    }
    float norm = (float)__builtin_sqrt(x * x + y * y);
    ans = (ans > norm) ? ans : norm;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float rvv_simple_seed_fp_v1(const float *restrict xs, const float *restrict ys, int m, float ans)
{
    if (m <= 0) {
        return ans;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);

    vfloat64m2_t vxsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    vfloat64m2_t vysum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (size_t i = 0; i < (size_t)m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)m - i);

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(xs + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(ys + i, vl);

        vfloat64m2_t vxd = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
        vfloat64m2_t vyd = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);

        vxsum = __riscv_vfadd_vv_f64m2_tu(vxsum, vxsum, vxd, vl);
        vysum = __riscv_vfadd_vv_f64m2_tu(vysum, vysum, vyd, vl);

        i += vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vxred = __riscv_vfredosum_vs_f64m2_f64m1(vxsum, vzero, vlmax);
    vfloat64m1_t vyred = __riscv_vfredosum_vs_f64m2_f64m1(vysum, vzero, vlmax);

    double x = __riscv_vfmv_f_s_f64m1_f64(vxred);
    double y = __riscv_vfmv_f_s_f64m1_f64(vyred);

    float norm = (float)__builtin_sqrt(x * x + y * y);
    ans = (ans > norm) ? ans : norm;
    return ans;
}
