/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4353
 * Dataset record id: teacher::codenet_a75a02dce1795ee7_simple_seed::grounded_direct_v1
 * sample_id: codenet_a75a02dce1795ee7_simple_seed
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
void codenet_simple_seed_fp_v1(const int *restrict vals, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        int v = vals[i];
        double dv = (double)v;
        double sum = (v >= 0) ? (dv * (dv + 1.0) * 0.5) : 0.0;
        out[i] = sum / dv;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const int *restrict vals, double *restrict out, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1(vals + i, vl);
        vbool32_t mask_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vbool32_t mask_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);

        vfloat64m2_t dv = __riscv_vfwcvt_f_x_v_f64m2(v, vl);
        vfloat64m2_t out_pos =
            __riscv_vfmul_vf_f64m2(__riscv_vfadd_vf_f64m2(dv, 1.0, vl), 0.5, vl);

        vfloat64m2_t out_v = __riscv_vfmv_v_f_f64m2(-0.0, vl);
        out_v = __riscv_vmerge_vvm_f64m2(out_v, out_pos, mask_pos, vl);

        vfloat64m2_t vzero = __riscv_vfmv_v_f_f64m2(0.0, vl);
        vfloat64m2_t vnan = __riscv_vfdiv_vv_f64m2(vzero, vzero, vl);
        out_v = __riscv_vmerge_vvm_f64m2(out_v, vnan, mask_zero, vl);

        __riscv_vse64_v_f64m2(out + i, out_v, vl);
        i += (int)vl;
    }
}
