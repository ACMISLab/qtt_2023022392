/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4720
 * Dataset record id: teacher::codenet_b72680894af6b5b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_b72680894af6b5b9_simple_seed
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
double simple_seed_fp_v1_retry_v1(const double *v, int n, double sum, double a, double *out) {
  sum /= a;
  int pos = 0;
  double acc = 0.0;
  while (pos < n) {
    double x = v[pos];
    double ax = (x < 0.0) ? -x : x;
    double y = x * sum + ax;
    out[pos] = y;
    acc += y;
    pos++;
  }
  return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp_v1_retry_v1(const double *v, int n, double sum, double a, double *out)
{
    sum /= a;

    if (n <= 0) {
        return 0.0;
    }

    size_t vl = __riscv_vsetvl_e64m1((size_t)n);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    int pos = 0;
    for (; pos + (int)vl <= n; pos += (int)vl) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(v + pos, vl);
        vbool64_t mneg = __riscv_vmflt_vf_f64m1_b64(vx, 0.0, vl);
        vfloat64m1_t vax = __riscv_vfneg_v_f64m1_m(mneg, vx, vl);

        vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vx, sum, vl);
        vfloat64m1_t vy = __riscv_vfadd_vv_f64m1(vprod, vax, vl);

        __riscv_vse64_v_f64m1(out + pos, vy, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vy, vl);
    }

    int remaining = n - pos;
    if (remaining > 0) {
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)remaining, vl);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, v + pos, vl);
        vbool64_t mneg = __riscv_vmflt_vf_f64m1_b64(vx, 0.0, vl);
        vfloat64m1_t vax = __riscv_vfneg_v_f64m1_m(mneg, vx, vl);

        vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1_m(m, vx, sum, vl);
        vfloat64m1_t vy = __riscv_vfadd_vv_f64m1_m(m, vprod, vax, vl);

        __riscv_vse64_v_f64m1_m(m, out + pos, vy, vl);
        vacc = __riscv_vfadd_vv_f64m1_m(m, vacc, vy, vl);
    }

    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
    return __riscv_vfmv_f_s_f64m1_f64(vsum);
}
