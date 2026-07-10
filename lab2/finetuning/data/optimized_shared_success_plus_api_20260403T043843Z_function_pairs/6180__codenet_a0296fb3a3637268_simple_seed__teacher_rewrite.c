/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6180
 * Dataset record id: teacher::codenet_a0296fb3a3637268_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a0296fb3a3637268_simple_seed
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
void f_ratio_digitsum_fp(const long long *restrict x, double *restrict y, int n) {
    for (int i = 0; i < n; ++i) {
        long long v = x[i];
        double ans = (double)v;

        unsigned long long cur = (unsigned long long)v;
        if (v < 0) cur = 0ull - cur;

        unsigned int sum = 0;
        for (int k = 0; k < 20; ++k) {
            unsigned long long active = (cur != 0ull);
            unsigned long long q = cur / 10ull;
            unsigned long long r = cur - q * 10ull;
            sum += (unsigned int)(r * active);
            cur = q;
        }

        y[i] = ans / (double)sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void f_ratio_digitsum_fp(const long long *restrict x, double *restrict y, int n) {
    if (n <= 0) return;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(x + i), vl);

        vint64m1_t sign = __riscv_vsra_vx_i64m1(vx, 63, vl);
        vint64m1_t tmp = __riscv_vxor_vv_i64m1(vx, sign, vl);
        vint64m1_t vabs_s = __riscv_vsub_vv_i64m1(tmp, sign, vl);
        vuint64m1_t vcur = __riscv_vreinterpret_v_i64m1_u64m1(vabs_s);

        vuint64m1_t vsum = __riscv_vmv_v_x_u64m1(0, vl);
        for (int k = 0; k < 20; ++k) {
            vuint64m1_t vq = __riscv_vdivu_vx_u64m1(vcur, 10ull, vl);
            vuint64m1_t vq10 = __riscv_vmul_vx_u64m1(vq, 10ull, vl);
            vuint64m1_t vr = __riscv_vsub_vv_u64m1(vcur, vq10, vl);
            vsum = __riscv_vadd_vv_u64m1(vsum, vr, vl);
            vcur = vq;
        }

        vfloat64m1_t vans = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat64m1_t vden = __riscv_vfcvt_f_xu_v_f64m1(vsum, vl);
        vfloat64m1_t vres = __riscv_vfdiv_vv_f64m1(vans, vden, vl);
        __riscv_vse64_v_f64m1(y + i, vres, vl);
        i += (int)vl;
    }
}
