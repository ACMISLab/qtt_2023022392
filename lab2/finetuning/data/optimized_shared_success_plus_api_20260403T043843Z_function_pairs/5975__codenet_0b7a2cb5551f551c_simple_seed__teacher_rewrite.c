/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5975
 * Dataset record id: teacher::codenet_0b7a2cb5551f551c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0b7a2cb5551f551c_simple_seed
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
double rvv_codenet_simple_seed_fp_v1(const double *restrict a, const double *restrict xy, double *restrict b)
{
    for (int i = 0; i < 3; ++i) {
        const int base = i * 3;
        b[i] = (a[base + 0] * xy[0]) + (a[base + 1] * xy[1]) + (a[base + 2] * xy[2]);
    }
    return b[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_codenet_simple_seed_fp_v1(const double *restrict a, const double *restrict xy, double *restrict b)
{
    const double xy0 = xy[0];
    const double xy1 = xy[1];
    const double xy2 = xy[2];

    const ptrdiff_t stride = (ptrdiff_t)3 * (ptrdiff_t)sizeof(double);

    int base = 0;
    while (base < 3) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(3 - base));
        const double *row = a + (size_t)base * (size_t)3;

        vfloat64m1_t vcol0 = __riscv_vlse64_v_f64m1(row + 0, stride, vl);
        vfloat64m1_t vcol1 = __riscv_vlse64_v_f64m1(row + 1, stride, vl);
        vfloat64m1_t vcol2 = __riscv_vlse64_v_f64m1(row + 2, stride, vl);

        vfloat64m1_t v0 = __riscv_vfmul_vf_f64m1(vcol0, xy0, vl);
        vfloat64m1_t v1 = __riscv_vfmul_vf_f64m1(vcol1, xy1, vl);
        vfloat64m1_t v2 = __riscv_vfmul_vf_f64m1(vcol2, xy2, vl);
        vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(v0, v1, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v2, vl);
        __riscv_vse64_v_f64m1(b + base, vsum, vl);

        base += (int)vl;
    }
    return b[0];
}
