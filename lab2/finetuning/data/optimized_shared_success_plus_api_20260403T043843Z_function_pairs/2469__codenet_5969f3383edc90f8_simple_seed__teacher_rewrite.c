/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2469
 * Dataset record id: teacher::codenet_5969f3383edc90f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_5969f3383edc90f8_simple_seed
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
double inv_recip_sum(const double *A, int N, double *inv_out) {
    double inv_sum = 0.0;
    if (N <= 0) return 0.0;
    for (int i = 0; i < N; ++i) {
        double ai = A[i];
        double denom = (ai != 0.0) ? ai : 1.0;
        double inv = 1.0 / denom;
        inv_out[i] = inv;
        inv_sum += inv;
    }
    return (inv_sum != 0.0) ? (1.0 / inv_sum) : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double inv_recip_sum(const double *A, int N, double *inv_out)
{
    if (N <= 0) {
        return 0.0;
    }

    size_t n = (size_t)N;
    size_t vl = __riscv_vsetvl_e64m1(n);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
    vfloat64m1_t vacc = vzero;

    for (size_t i = 0; i < n; i += vl) {
        size_t remaining = n - i;
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vl);

        vfloat64m1_t va = __riscv_vle64_v_f64m1_m(m, A + i, vl);
        vbool64_t mz = __riscv_vmfeq_vf_f64m1_b64(va, 0.0, vl);
        vfloat64m1_t denom = __riscv_vfmerge_vfm_f64m1(va, 1.0, mz, vl);
        vfloat64m1_t inv = __riscv_vfdiv_vv_f64m1(vone, denom, vl);
        inv = __riscv_vmerge_vvm_f64m1(vzero, inv, m, vl);

        __riscv_vse64_v_f64m1_m(m, inv_out + i, inv, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, inv, vl);
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vl1);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vinit, vl);
    double inv_sum;
    __riscv_vse64_v_f64m1(&inv_sum, vsum, vl1);

    return (inv_sum != 0.0) ? (1.0 / inv_sum) : 0.0;
}
