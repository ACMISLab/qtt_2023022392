/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2897
 * Dataset record id: teacher::codenet_6ab0029039fe5466_simple_seed::grounded_direct_v1
 * sample_id: codenet_6ab0029039fe5466_simple_seed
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
void comb_batch_to_float(const int *restrict a, int b, float *restrict out, int n) {
    typedef long double ld;
    for (int i = 0; i < n; ++i) {
        ld ans = 1.0L;
        int ai = a[i];
        for (int q = 0; q < b; ++q) {
            ans *= (ld)(ai - q);
            ans /= (ld)(q + 1);
        }
        out[i] = (float)ans;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void comb_batch_to_float(const int *restrict a, int b, float *restrict out, int n)
{
    if (n <= 0) {
        return;
    }

    if (b <= 0) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
            __riscv_vse32_v_f32m1(out + i, vone, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vai_i32 = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint64m2_t vai_i64 = __riscv_vwadd_vx_i64m2(vai_i32, (int32_t)0, vl);
        vfloat64m2_t vai = __riscv_vfcvt_f_x_v_f64m2(vai_i64, vl);
        vfloat64m2_t vans = __riscv_vfmv_v_f_f64m2(1.0, vl);

        for (int q = 0; q < b; ++q) {
            vfloat64m2_t vterm = __riscv_vfsub_vf_f64m2(vai, (double)q, vl);
            vans = __riscv_vfmul_vv_f64m2(vans, vterm, vl);
            vans = __riscv_vfdiv_vf_f64m2(vans, (double)(q + 1), vl);
        }

        vfloat32m1_t vans_f = __riscv_vfncvt_f_f_w_f32m1(vans, vl);
        __riscv_vse32_v_f32m1(out + i, vans_f, vl);
        i += (int)vl;
    }
}
