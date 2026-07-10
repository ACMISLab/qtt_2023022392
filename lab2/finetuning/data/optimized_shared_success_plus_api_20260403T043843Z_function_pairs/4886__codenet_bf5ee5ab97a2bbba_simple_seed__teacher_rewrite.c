/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4886
 * Dataset record id: teacher::codenet_bf5ee5ab97a2bbba_simple_seed::grounded_direct_v1
 * sample_id: codenet_bf5ee5ab97a2bbba_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict dp_n, int n)
{
    double probability = 0.0;
    for (int i = n / 2 + 1; i <= n; ++i)
        probability += dp_n[i];
    return probability;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict dp_n, int n)
{
    long long n_ll = (long long)n;
    long long start = (long long)(n / 2) + 1;
    if (start > n_ll) {
        return 0.0;
    }

    const double *p = dp_n + (size_t)start;
    size_t len = (size_t)(n_ll - start + 1);

    size_t vlmax = __riscv_vsetvl_e64m1(len);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    while (i + vlmax <= len) {
        vfloat64m1_t v = __riscv_vle64_v_f64m1(p + i, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vlmax);
        i += vlmax;
    }

    size_t tail = len - i;
    if (tail) {
        vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, tail, vlmax);
        vfloat64m1_t v = __riscv_vle64_v_f64m1_m(m, p + i, vlmax);
        vsum = __riscv_vfadd_vv_f64m1_m(m, vsum, v, vlmax);
    }

    vfloat64m1_t z1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vsum, z1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
