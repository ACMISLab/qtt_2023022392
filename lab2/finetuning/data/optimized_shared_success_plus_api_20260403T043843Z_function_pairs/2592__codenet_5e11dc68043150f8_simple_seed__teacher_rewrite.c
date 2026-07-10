/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2592
 * Dataset record id: teacher::codenet_5e11dc68043150f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_5e11dc68043150f8_simple_seed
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
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n, int k, float mx) {
    long long cnt = 0;
    const long long limit = (long long)n + (long long)k;

    for (int i = 0; i < n && cnt <= limit; ++i) {
        const double x = (double)a[i] / (double)mx;
        long long add = (long long)x; /* trunc toward zero */
        if ((double)add != x && x > 0.0) {
            add += 1; /* ceil for positive non-integers */
        }
        cnt += add;
    }

    return (cnt <= limit) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n, int k, float mx) {
    long long cnt = 0;
    const long long limit = (long long)n + (long long)k;

    if (n <= 0) {
        return (cnt <= limit) ? 1 : 0;
    }

    const double mx_d = (double)mx;
    size_t vlmax = __riscv_vsetvl_e32mf2((size_t)n);
    int step = (int)vlmax;

    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    for (; i + step <= n; i += step) {
        size_t vl = vlmax;

        vfloat32mf2_t va32 = __riscv_vle32_v_f32mf2(a + i, vl);
        vfloat64m1_t va = __riscv_vfwcvt_f_f_v_f64m1(va32, vl);
        vfloat64m1_t x = __riscv_vfdiv_vf_f64m1(va, mx_d, vl);

        vint64m1_t add = __riscv_vfcvt_x_f_v_i64m1(x, vl);
        vfloat64m1_t add_f = __riscv_vfcvt_f_x_v_f64m1(add, vl);

        vbool64_t not_int = __riscv_vmfne_vv_f64m1_b64(add_f, x, vl);
        vbool64_t pos = __riscv_vmfgt_vf_f64m1_b64(x, 0.0, vl);
        vbool64_t inc = __riscv_vmand_mm_b64(not_int, pos, vl);

        add = __riscv_vadd_vx_i64m1_m(inc, add, 1LL, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, add, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    __riscv_vse64_v_i64m1((long *)&cnt, vsum, (size_t)1);

    for (; i < n; ++i) {
        const double x = (double)a[i] / mx_d;
        long long add = (long long)x;
        if ((double)add != x && x > 0.0) {
            add += 1;
        }
        cnt += add;
    }

    return (cnt <= limit) ? 1 : 0;
}
