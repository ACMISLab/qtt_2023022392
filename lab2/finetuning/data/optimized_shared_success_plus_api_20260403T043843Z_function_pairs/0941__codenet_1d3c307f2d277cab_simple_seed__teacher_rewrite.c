/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0941
 * Dataset record id: teacher::codenet_1d3c307f2d277cab_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d3c307f2d277cab_simple_seed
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
double simple_seed_fp_v1_retry_v1(const char *s, int n, double a, double b, double *out) {
    if (!s || !out || n <= 0) return 0.0;
    for (int i = 0; i < n; ++i) {
        int ch = (unsigned char)s[i];
        int d = (unsigned)(ch - '0') <= 9u ? (ch - '0') : 0;
        double num = a + (double)d * b + (b - 1.0);
        long long t = (long long)(num >= 0.0 ? num : -num);
        int sum = 0;
        while (t >= 10) {
            sum += (int)(t % 10);
            t /= 10;
        }
        sum += (int)t;
        out[i] = num / (double)(sum ? sum : 1);
    }
    return (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp_v1_retry_v1(const char *s, int n, double a, double b, double *out)
{
    if (!s || !out || n <= 0) return 0.0;

    int64_t d_buf[256];
    const double c0 = b - 1.0;

    for (int i = 0; i < n; ) {
        int remaining = n - i;
        size_t chunk = (size_t)(remaining > (int)(sizeof(d_buf) / sizeof(d_buf[0])) ? (int)(sizeof(d_buf) / sizeof(d_buf[0])) : remaining);
        size_t vl = __riscv_vsetvl_e64m1(chunk);

        const unsigned char *sp = (const unsigned char *)s + i;
        for (size_t j = 0; j < vl; ++j) {
            unsigned char ch = sp[j];
            int d = ((unsigned)(ch - (unsigned char)'0') <= 9u) ? (int)(ch - (unsigned char)'0') : 0;
            d_buf[j] = (int64_t)d;
        }

        vint64m1_t vd = __riscv_vle64_v_i64m1((const int64_t *)d_buf, vl);
        vfloat64m1_t vdf = __riscv_vfcvt_f_x_v_f64m1(vd, vl);

        vfloat64m1_t vnum = __riscv_vfmul_vf_f64m1(vdf, b, vl);
        vnum = __riscv_vfadd_vf_f64m1(vnum, a, vl);
        vnum = __riscv_vfadd_vf_f64m1(vnum, c0, vl);

        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vnum, vl);
        vint64m1_t vt = __riscv_vfcvt_rtz_x_f_v_i64m1(vabs, vl);

        vint64m1_t vcur = vt;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        for (int iter = 0; iter < 18; ++iter) {
            vbool64_t m = __riscv_vmsge_vx_i64m1_b64(vcur, 10, vl);
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vcur, 10, vl);
            vsum = __riscv_vadd_vv_i64m1_m(m, vsum, vrem, vl);
            vcur = __riscv_vdiv_vx_i64m1_m(m, vcur, 10, vl);
        }
        vsum = __riscv_vadd_vv_i64m1(vsum, vcur, vl);

        vbool64_t mz = __riscv_vmseq_vx_i64m1_b64(vsum, 0, vl);
        vint64m1_t vden_i = __riscv_vadd_vx_i64m1_m(mz, vsum, 1, vl);
        vfloat64m1_t vden = __riscv_vfcvt_f_x_v_f64m1(vden_i, vl);

        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vnum, vden, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (int)vl;
    }

    return (double)n;
}
