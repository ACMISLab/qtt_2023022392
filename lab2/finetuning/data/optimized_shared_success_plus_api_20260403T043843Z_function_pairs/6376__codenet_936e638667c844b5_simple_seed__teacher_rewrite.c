/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6376
 * Dataset record id: teacher::codenet_936e638667c844b5_simple_seed::skeleton_first_v1
 * sample_id: codenet_936e638667c844b5_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(int st, int maxt, double sv, double *restrict h)
{
    for (int t = 2 * st; t <= maxt * 2; ++t) {
        double v = sv + ((double)t - 2.0 * (double)st) / 2.0;
        double cur = h[t];
        h[t] = (cur < v) ? cur : v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(int st, int maxt, double sv, double *restrict h)
{
    if (st > maxt) return;

    int t0 = 2 * st;
    int t1 = maxt * 2;
    int n = t1 - t0 + 1;
    if (n <= 0) return;

    double *p = h + t0;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vcur = __riscv_vle64_v_f64m1(p + i, vl);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vfloat64m1_t fidx = __riscv_vfcvt_f_xu_v_f64m1(vid, vl);
        double base = sv + 0.5 * (double)i;
        vfloat64m1_t vval = __riscv_vfmul_vf_f64m1(fidx, 0.5, vl);
        vval = __riscv_vfadd_vf_f64m1(vval, base, vl);

        vfloat64m1_t vout = __riscv_vfmin_vv_f64m1(vcur, vval, vl);
        __riscv_vse64_v_f64m1(p + i, vout, vl);

        i += (int)vl;
    }
}
