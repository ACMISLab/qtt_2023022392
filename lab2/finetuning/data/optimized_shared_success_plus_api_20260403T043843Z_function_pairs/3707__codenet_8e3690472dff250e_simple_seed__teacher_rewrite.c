/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3707
 * Dataset record id: teacher::codenet_8e3690472dff250e_simple_seed::grounded_direct_v1
 * sample_id: codenet_8e3690472dff250e_simple_seed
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
void update(int s, int len, double v, double *restrict lim) {
    int start = s * 2;
    int l = len * 2;
    int end = start + l;
    for (int i = start; i <= end; ++i) {
        double x = lim[i];
        lim[i] = (x < v) ? x : v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update(int s, int len, double v, double *restrict lim)
{
    int start = s * 2;
    int l = len * 2;
    if (l < 0) return;

    int n = l + 1;
    double *base = lim + start;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m4((size_t)(n - i));
        vfloat64m4_t vx = __riscv_vle64_v_f64m4(base + i, vl);
        vbool16_t m = __riscv_vmflt_vf_f64m4_b16(vx, v, vl);
        vfloat64m4_t vv = __riscv_vfmv_v_f_f64m4(v, vl);
        vfloat64m4_t vout = __riscv_vmerge_vvm_f64m4(vv, vx, m, vl);
        __riscv_vse64_v_f64m4(base + i, vout, vl);
        i += (int)vl;
    }
}
