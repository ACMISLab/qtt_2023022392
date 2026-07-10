/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2358
 * Dataset record id: teacher::codenet_55bdd628e79d71e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_55bdd628e79d71e8_simple_seed
 * split: train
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
double expectedValue(const double *in, double *out, int value){
    double sum = 0.0;
    double div = 1.0 / (double)value;
    for(int i = 0; i < value; ++i){
        double t = in[i] * ((double)(i + 1) * div);
        out[i] = t;
        sum += t;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double expectedValue(const double *in, double *out, int value)
{
    double div = 1.0 / (double)value;
    double sum = 0.0;

    if (value <= 0) return sum;

    int n = value;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);

        vuint64m1_t vidu = __riscv_vid_v_u64m1(vl);
        vfloat64m1_t vidf = __riscv_vfcvt_f_xu_v_f64m1(vidu, vl);
        vfloat64m1_t vidx = __riscv_vfadd_vf_f64m1(vidf, (double)(i + 1), vl);
        vfloat64m1_t vscale = __riscv_vfmul_vf_f64m1(vidx, div, vl);
        vfloat64m1_t vt = __riscv_vfmul_vv_f64m1(vin, vscale, vl);

        __riscv_vse64_v_f64m1(out + i, vt, vl);
        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vt, vl);
        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
    sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    return sum;
}
