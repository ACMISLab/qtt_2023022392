/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6416
 * Dataset record id: teacher::codenet_de21e889c291dcd2_simple_seed::skeleton_first_v1
 * sample_id: codenet_de21e889c291dcd2_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(int N, const double *restrict S, const double *restrict C, const double *restrict F, double *restrict ans)
{
    extern double ceil(double);

    if (N <= 0) return;

    for (int i = 0; i < N; ++i) ans[i] = 0.0;

    for (int i = 0; i < N - 1; ++i)
    {
        double time = S[i] + C[i];
        for (int j = i + 1; j < N - 1; ++j)
        {
            const double sj = S[j];
            const double cj = C[j];
            const double fj = F[j];
            const double direct = sj + cj;
            const double waited = sj + ceil((time - sj) / fj) * fj + cj;
            time = (time < sj) ? direct : waited;
        }
        ans[i] = time;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(int N, const double *restrict S, const double *restrict C, const double *restrict F, double *restrict ans)
{
    if (N <= 0) return;
    if (N == 1) {
        ans[0] = 0.0;
        return;
    }

    const int m = N - 1;
    for (int i0 = 0; i0 < m; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - i0));

        vfloat64m1_t vtime =
            __riscv_vfadd_vv_f64m1(__riscv_vle64_v_f64m1(S + i0, vl), __riscv_vle64_v_f64m1(C + i0, vl), vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vi = __riscv_vadd_vx_u64m1(vid, (uint64_t)i0, vl);

        for (int j = i0 + 1; j < m; ++j) {
            const double sj = S[j];
            const double cj = C[j];
            const double fj = F[j];
            const double direct = sj + cj;

            vbool64_t m_act = __riscv_vmsltu_vx_u64m1_b64(vi, (uint64_t)j, vl);

            vfloat64m1_t q = __riscv_vfdiv_vf_f64m1(__riscv_vfsub_vf_f64m1(vtime, sj, vl), fj, vl);
            vint64m1_t qi = __riscv_vfcvt_rtz_x_f_v_i64m1(q, vl);
            vfloat64m1_t qtr = __riscv_vfcvt_f_x_v_f64m1(qi, vl);
            vbool64_t inc = __riscv_vmflt_vv_f64m1_b64(qtr, q, vl);
            vfloat64m1_t qceil = __riscv_vmerge_vvm_f64m1(qtr, __riscv_vfadd_vf_f64m1(qtr, 1.0, vl), inc, vl);

            vfloat64m1_t waited = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(qceil, fj, vl), sj, vl);
            waited = __riscv_vfadd_vf_f64m1(waited, cj, vl);

            vfloat64m1_t vdirect = __riscv_vfmv_v_f_f64m1(direct, vl);
            vbool64_t m_lt = __riscv_vmflt_vf_f64m1_b64(vtime, sj, vl);
            vfloat64m1_t next = __riscv_vmerge_vvm_f64m1(waited, vdirect, m_lt, vl);

            vtime = __riscv_vmerge_vvm_f64m1(vtime, next, m_act, vl);
        }

        __riscv_vse64_v_f64m1(ans + i0, vtime, vl);
        i0 += (int)vl;
    }

    ans[N - 1] = 0.0;
}
