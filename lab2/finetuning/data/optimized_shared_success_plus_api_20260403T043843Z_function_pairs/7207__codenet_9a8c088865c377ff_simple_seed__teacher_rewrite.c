/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7207
 * Dataset record id: teacher::codenet_9a8c088865c377ff_simple_seed::skeleton_first_v1
 * sample_id: codenet_9a8c088865c377ff_simple_seed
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
double simple_seed(const double *in, double *out, int n) {
    int i = 0;
    double global_best = -1e300;
    while (i < n) {
        double x = in[i];
        double ax = x < 0.0 ? -x : x;
        double scale = ax * 100.0 + 1.0;
        double q = (double)((long long)(x / scale));
        double base = q * scale;
        double cand = base + 5.0 * scale - 1.0;
        double denom = (cand < 0.0 ? -cand : cand) + 1.0;
        double score = cand / denom;
        out[i] = score;
        global_best = score > global_best ? score : global_best;
        i++;
    }
    return global_best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *in, double *out, int n)
{
    double global_best = -1e300;
    if (n <= 0) return global_best;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(global_best, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(in + i, vl);
        vfloat64m1_t vax = __riscv_vfabs_v_f64m1(vx, vl);

        vfloat64m1_t vscale = __riscv_vfmul_vf_f64m1(vax, 100.0, vl);
        vscale = __riscv_vfadd_vf_f64m1(vscale, 1.0, vl);

        vfloat64m1_t vdiv = __riscv_vfdiv_vv_f64m1(vx, vscale, vl);
        vint64m1_t vqi = __riscv_vfcvt_rtz_x_f_v_i64m1(vdiv, vl);
        vfloat64m1_t vq = __riscv_vfcvt_f_x_v_f64m1(vqi, vl);
        vfloat64m1_t vbase = __riscv_vfmul_vv_f64m1(vq, vscale, vl);

        vfloat64m1_t vtmp = __riscv_vfmul_vf_f64m1(vscale, 5.0, vl);
        vtmp = __riscv_vfadd_vf_f64m1(vtmp, -1.0, vl);

        vfloat64m1_t vcand = __riscv_vfadd_vv_f64m1(vbase, vtmp, vl);
        vfloat64m1_t vden = __riscv_vfabs_v_f64m1(vcand, vl);
        vden = __riscv_vfadd_vf_f64m1(vden, 1.0, vl);

        vfloat64m1_t vscore = __riscv_vfdiv_vv_f64m1(vcand, vden, vl);
        __riscv_vse64_v_f64m1(out + i, vscore, vl);

        vmax = __riscv_vfmax_vv_f64m1(vmax, vscore, vl);

        i += (int)vl;
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(global_best, vlmax);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vlmax);
    global_best = __riscv_vfmv_f_s_f64m1_f64(vred);
    return global_best;
}
