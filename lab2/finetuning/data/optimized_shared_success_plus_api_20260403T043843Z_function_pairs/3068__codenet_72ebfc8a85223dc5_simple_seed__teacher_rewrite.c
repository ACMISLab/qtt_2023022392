/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3068
 * Dataset record id: teacher::codenet_72ebfc8a85223dc5_simple_seed::grounded_direct_v1
 * sample_id: codenet_72ebfc8a85223dc5_simple_seed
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
double codenet_simple_seed_fp_v1(int N, double K, double *restrict out)
{
    if (N <= 0) return 0.0;

    double sum = 0.0;
    for (int i = 1; i <= N; ++i) {
        double a = (double)i;
        double cnt = 1.0;
        while (a <= K - 1.0) {
            cnt *= 0.5;
            a *= 2.0;
        }
        double contrib = cnt / (double)N;
        sum += contrib;
        out[i - 1] = contrib;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(int N, double K, double *restrict out)
{
    if (N <= 0) return 0.0;

    const double threshold = K - 1.0;
    const double invN = 1.0 / (double)N;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)N);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int base = 0;
    while (base < N) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(N - base));

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vind = __riscv_vadd_vx_u64m1(vid, (uint64_t)(base + 1), vl);
        vfloat64m1_t va = __riscv_vfcvt_f_xu_v_f64m1(vind, vl);
        vfloat64m1_t vcnt = __riscv_vfmv_v_f_f64m1(1.0, vl);

        for (;;) {
            vbool64_t m = __riscv_vmfle_vf_f64m1_b64(va, threshold, vl);
            if (__riscv_vcpop_m_b64(m, vl) == 0) {
                break;
            }

            vfloat64m1_t va2 = __riscv_vfmul_vf_f64m1(va, 2.0, vl);
            vfloat64m1_t vcnt2 = __riscv_vfmul_vf_f64m1(vcnt, 0.5, vl);
            va = __riscv_vmerge_vvm_f64m1(va, va2, m, vl);
            vcnt = __riscv_vmerge_vvm_f64m1(vcnt, vcnt2, m, vl);
        }

        vfloat64m1_t vcontrib = __riscv_vfmul_vf_f64m1(vcnt, invN, vl);
        __riscv_vse64_v_f64m1(out + base, vcontrib, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vcontrib, vl);

        base += (int)vl;
    }

    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero1, vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vred, 1);
    return sum;
}
