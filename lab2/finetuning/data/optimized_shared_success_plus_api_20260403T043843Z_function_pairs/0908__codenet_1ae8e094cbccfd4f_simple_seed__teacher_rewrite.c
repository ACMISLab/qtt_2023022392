/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0908
 * Dataset record id: teacher::codenet_1ae8e094cbccfd4f_simple_seed::grounded_direct_v1
 * sample_id: codenet_1ae8e094cbccfd4f_simple_seed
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
_Bool judge(double x, const double *restrict a, int n, long long K) {
    long long cnt = 0;
    for (int i = 0; i < n; ++i) {
        double y = a[i] / x;
        long long t = (long long)y;
        long long c = ((double)t == y) ? t : (y > 0.0 ? (t + 1) : t);
        cnt += c - 1;
    }
    return cnt <= K;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool judge(double x, const double *restrict a, int n, long long K)
{
    long long cnt = 0;
    if (n > 0) {
        const size_t vlmax = __riscv_vsetvlmax_e64m1();
        vint64m1_t vcnt = __riscv_vmv_v_x_i64m1(0, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vlmax);
            vfloat64m1_t vy = __riscv_vfdiv_vf_f64m1(va, x, vlmax);

            vint64m1_t vt = __riscv_vfcvt_x_f_v_i64m1(vy, vlmax);
            vfloat64m1_t vt_d = __riscv_vfcvt_f_x_v_f64m1(vt, vlmax);

            vbool64_t mask_int = __riscv_vmfeq_vv_f64m1_b64(vt_d, vy, vlmax);
            vbool64_t mask_pos = __riscv_vmfgt_vf_f64m1_b64(vy, 0.0, vlmax);
            vbool64_t mask_inc = __riscv_vmand_mm_b64(mask_pos, __riscv_vmnot_m_b64(mask_int, vlmax), vlmax);

            vint64m1_t vc = __riscv_vadd_vx_i64m1_m(mask_inc, vt, 1, vlmax);
            vint64m1_t vcontrib = __riscv_vsub_vx_i64m1(vc, 1, vlmax);
            vcnt = __riscv_vadd_vv_i64m1(vcnt, vcontrib, vlmax);
        }

        cnt = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(
            vcnt, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax));

        for (; i < n; ++i) {
            double y = a[i] / x;
            long long t = (long long)y;
            long long c = ((double)t == y) ? t : (y > 0.0 ? (t + 1) : t);
            cnt += c - 1;
        }
    }
    return cnt <= K;
}
