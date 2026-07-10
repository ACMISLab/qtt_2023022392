/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6251
 * Dataset record id: teacher::codenet_cb0c6e9367a6af28_simple_seed::whitelist_strict_v1
 * sample_id: codenet_cb0c6e9367a6af28_simple_seed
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
_Bool check(double length, int K, const double *restrict logs, int n) {
    long long count = 0;
    const long long cap = (long long)K + 1;

    for (int i = 0; i < n; ++i) {
        double t = logs[i] / length;

        long long ti = (long long)t; /* trunc toward zero */
        long long ceil_t = ((double)ti == t) ? ti : ((t > 0.0) ? (ti + 1) : ti);

        count += (ceil_t - 1);
        count = (count > cap) ? cap : count;
    }

    return count <= (long long)K;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool check(double length, int K, const double *restrict logs, int n)
{
    const long long cap = (long long)K + 1;

    if (n <= 0) return 0LL <= (long long)K;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vlogs = __riscv_vle64_v_f64m1(logs + i, vl);
        vfloat64m1_t vt = __riscv_vfdiv_vf_f64m1(vlogs, length, vl);

        vint64m1_t vti = __riscv_vfcvt_rtz_x_f_v_i64m1(vt, vl);
        vfloat64m1_t vti_f = __riscv_vfcvt_f_x_v_f64m1(vti, vl);
        vbool64_t mfrac = __riscv_vmflt_vv_f64m1_b64(vti_f, vt, vl);
        vint64m1_t vceil = __riscv_vadd_vx_i64m1_m(mfrac, vti, 1, vl);
        vint64m1_t vcuts = __riscv_vadd_vx_i64m1(vceil, -1, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vcuts, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    long long count = __riscv_vmv_x_s_i64m1_i64(vred);

    count = (count > cap) ? cap : count;
    return count <= (long long)K;
}
