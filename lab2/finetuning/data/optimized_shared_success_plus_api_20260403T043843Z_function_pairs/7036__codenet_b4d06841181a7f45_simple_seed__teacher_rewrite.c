/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7036
 * Dataset record id: teacher::codenet_b4d06841181a7f45_simple_seed::grounded_direct_v1
 * sample_id: codenet_b4d06841181a7f45_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_seed_fp_v1_retry_v1(const double *in, double *out, int n, double scale){
    for(int i = 0; i < n; ++i){
        double x = in[i];
        double ax = x < 0.0 ? -x : x;
        double sqi = __builtin_sqrt(ax);
        out[i] = x + scale * sqi;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fp_v1_retry_v1(const double *in, double *out, int n, double scale)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(in + i, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vx, vl);
        vfloat64m1_t vsqrt = __riscv_vfsqrt_v_f64m1(vabs, vl);
        vfloat64m1_t vout = __riscv_vfmacc_vf_f64m1(vx, scale, vsqrt, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);
        i += (int)vl;
    }
}
