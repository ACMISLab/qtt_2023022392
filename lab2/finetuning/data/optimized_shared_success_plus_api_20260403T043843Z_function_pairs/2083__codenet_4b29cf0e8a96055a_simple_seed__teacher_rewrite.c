/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2083
 * Dataset record id: teacher::codenet_4b29cf0e8a96055a_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b29cf0e8a96055a_simple_seed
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
double simple_seed(const double *src, double *dst, int n, double k) {
    int i = 0;
    double acc = 0.0;
    while (i < n) {
        double x = src[i];
        double y = x * k + (double)i * 1e-6;
        dst[i] = y;
        acc += y;
        i++;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *src, double *dst, int n, double k)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t i = 0;
    const size_t n_u = (size_t)n;
    const double scale = 1e-6;

    size_t vlmax = __riscv_vsetvl_e64m1(n_u);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e64m1(n_u - i);

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(src + i, vl);
        vfloat64m1_t vy = __riscv_vfmul_vf_f64m1(vx, k, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vidx = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);
        vfloat64m1_t vpos = __riscv_vfcvt_f_xu_v_f64m1(vidx, vl);
        vfloat64m1_t voff = __riscv_vfmul_vf_f64m1(vpos, scale, vl);
        vy = __riscv_vfadd_vv_f64m1(vy, voff, vl);

        __riscv_vse64_v_f64m1(dst + i, vy, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vy, vl);

        i += vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}
