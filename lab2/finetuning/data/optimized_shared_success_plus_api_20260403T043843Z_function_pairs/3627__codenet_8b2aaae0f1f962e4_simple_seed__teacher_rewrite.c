/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3627
 * Dataset record id: teacher::codenet_8b2aaae0f1f962e4_simple_seed::grounded_direct_v1
 * sample_id: codenet_8b2aaae0f1f962e4_simple_seed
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
int rvv_pos_fp_seed(long long K,
                    const float *restrict H,
                    int N,
                    long long A,
                    long long B,
                    long long INF)
{
    long long num = 0;
    int jg = 0;
    const double KB = (double)K * (double)B;
    const double invA = 1.0 / (double)A;

    for (int i = 0; i < N; ++i) {
        const double diff = (double)H[i] - KB;
        if (diff > 0.0) {
            const double x = diff * invA;          /* (H[i] - K*B) / A */
            long long q = (long long)x;            /* floor(x) for x > 0 */
            if ((double)q < x) q += 1;             /* ceil(x) */
            num += q;
            if (num > INF) jg = 1;
        }
    }

    return (num <= K) || jg;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_pos_fp_seed(long long K, const float *restrict H, int N, long long A, long long B, long long INF)
{
    if (N <= 0) {
        return (0LL <= K);
    }

    const double KB = (double)K * (double)B;
    const double invA = 1.0 / (double)A;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(N - i));

        vfloat32m1_t vHf = __riscv_vle32_v_f32m1(H + i, vl);
        vfloat64m2_t vH = __riscv_vfwcvt_f_f_v_f64m2(vHf, vl);

        vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(vH, __riscv_vfmv_v_f_f64m2(KB, vl), vl);
        vbool32_t mpos = __riscv_vmfgt_vf_f64m2_b32(vdiff, 0.0, vl);

        vfloat64m2_t vx = __riscv_vfmul_vv_f64m2(vdiff, __riscv_vfmv_v_f_f64m2(invA, vl), vl);
        vint64m2_t vq = __riscv_vfcvt_rtz_x_f_v_i64m2(vx, vl);
        vfloat64m2_t vq_d = __riscv_vfcvt_f_x_v_f64m2(vq, vl);
        vbool32_t minc = __riscv_vmflt_vv_f64m2_b32(vq_d, vx, vl);
        minc = __riscv_vmand_mm_b32(minc, mpos, vl);
        vq = __riscv_vadd_vx_i64m2_m(minc, vq, 1, vl);

        vint64m2_t vq_pos = __riscv_vmerge_vvm_i64m2(__riscv_vmv_v_x_i64m2(0, vl), vq, mpos, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vq_pos, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    long long num = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    int jg = ((num > INF) && (num > 0));
    return (num <= K) || jg;
}
