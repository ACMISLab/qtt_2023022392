/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6352
 * Dataset record id: teacher::codenet_718df4ec9fd1bf65_simple_seed::skeleton_first_v1
 * sample_id: codenet_718df4ec9fd1bf65_simple_seed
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
int check(const double *restrict arr, int n, int k, double mid) {
    long long cut = 0;
    int ok = 1;

    for (int i = 0; i < n; ++i) {
        double x = ok ? (arr[i] / mid) : 0.0;
        long long t = (long long)x;
        long long c = (x > (double)t) ? (t + 1) : t; /* ceil(x) via trunc+adjust */
        long long inc = ok ? (c - 1) : 0;

        long long new_cut = cut + inc;
        ok = ok & (new_cut <= (long long)k);
        cut = ok ? new_cut : cut;
    }

    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const double *restrict arr, int n, int k, double mid)
{
    if (n <= 0) return 1;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(arr + i, vl);
        vx = __riscv_vfdiv_vf_f64m1(vx, mid, vl);

        vint64m1_t vt = __riscv_vfcvt_rtz_x_f_v_i64m1(vx, vl);
        vfloat64m1_t vtf = __riscv_vfcvt_f_x_v_f64m1(vt, vl);

        vbool64_t m = __riscv_vmfgt_vv_f64m1_b64(vx, vtf, vl);
        vint64m1_t vt1 = __riscv_vadd_vx_i64m1(vt, 1, vl);
        vint64m1_t vc = __riscv_vmerge_vvm_i64m1(vt, vt1, m, vl);
        vc = __riscv_vsub_vx_i64m1(vc, 1, vl);

        vacc = __riscv_vadd_vv_i64m1(vacc, vc, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    long long cut = __riscv_vmv_x_s_i64m1_i64(vred);
    return cut <= (long long)k;
}
