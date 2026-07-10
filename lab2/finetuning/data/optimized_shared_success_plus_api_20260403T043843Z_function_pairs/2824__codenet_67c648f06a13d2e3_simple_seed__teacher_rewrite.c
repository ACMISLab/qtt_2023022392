/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2824
 * Dataset record id: teacher::codenet_67c648f06a13d2e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_67c648f06a13d2e3_simple_seed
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
double mean_fp(const float *restrict s, int n) {
    if (n <= 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double)s[i];
    }
    return sum / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double mean_fp(const float *restrict s, int n)
{
    if (n <= 0) return 0.0;

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vfloat32m1_t vzero32 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vl);

    for (int i = 0; i < n; i += (int)vl) {
        size_t rem = (size_t)(n - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        vfloat32m1_t vx = __riscv_vle32_v_f32m1_m(m, s + i, vl);
        vx = __riscv_vmerge_vvm_f32m1(vzero32, vx, m, vl);
        vfloat64m2_t vxd = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, vxd, vl);
    }

    vfloat64m1_t vzero64 = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero64, vl);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vsum);

    return sum / (double)n;
}
