/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0829
 * Dataset record id: teacher::codenet_12fdf711d52a23cc_simple_seed::grounded_direct_v1
 * sample_id: codenet_12fdf711d52a23cc_simple_seed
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
double rvv_seed_max_window_half(const double *restrict exp_acm, long long N, long long K, long long *restrict out_max_i) {
    if (out_max_i) *out_max_i = -1;
    if (!exp_acm || N <= 0 || K <= 0 || K > N) return 0.0;

    double max_e = 0.0;
    long long max_i = -1;

    for (long long i = K - 1; i < N; ++i) {
        double this_exp = exp_acm[i + 1] - exp_acm[i + 1 - K];
        int gt = (this_exp > max_e);
        max_i = gt ? i : max_i;
        max_e = gt ? this_exp : max_e;
    }

    if (out_max_i) *out_max_i = max_i;
    return max_e * 0.5;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_max_window_half(const double *restrict exp_acm, long long N, long long K,
                                long long *restrict out_max_i)
{
    if (out_max_i) *out_max_i = -1;
    if (!exp_acm || N <= 0 || K <= 0 || K > N) return 0.0;

    const long long count_ll = N - K + 1;
    const size_t count = (size_t)count_ll;
    const double *a = exp_acm + K;
    const double *b = exp_acm;

    size_t vlmax = __riscv_vsetvl_e64m1(count);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vuint64m1_t vmax_i = __riscv_vmv_v_x_u64m1(0, vlmax);

    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);

    size_t idx = 0;
    for (; idx + vlmax <= count; idx += vlmax) {
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + idx, vlmax);
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + idx, vlmax);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(va, vb, vlmax);

        const uint64_t base_i = (uint64_t)(K - 1 + (long long)idx);
        vuint64m1_t vi = __riscv_vadd_vx_u64m1(vid, base_i, vlmax);

        vbool64_t mgt = __riscv_vmfgt_vv_f64m1_b64(vd, vmax, vlmax);
        vmax = __riscv_vmerge_vvm_f64m1(vmax, vd, mgt, vlmax);
        vmax_i = __riscv_vmerge_vvm_u64m1(vmax_i, vi, mgt, vlmax);
    }

    const size_t rem = count - idx;
    if (rem) {
        vbool64_t mrem = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)rem, vlmax);
        vfloat64m1_t va = __riscv_vle64_v_f64m1_m(mrem, a + idx, vlmax);
        vfloat64m1_t vb = __riscv_vle64_v_f64m1_m(mrem, b + idx, vlmax);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(va, vb, vlmax);

        const uint64_t base_i = (uint64_t)(K - 1 + (long long)idx);
        vuint64m1_t vi = __riscv_vadd_vx_u64m1(vid, base_i, vlmax);

        vbool64_t mgt = __riscv_vmfgt_vv_f64m1_b64(vd, vmax, vlmax);
        mgt = __riscv_vmand_mm_b64(mgt, mrem, vlmax);
        vmax = __riscv_vmerge_vvm_f64m1(vmax, vd, mgt, vlmax);
        vmax_i = __riscv_vmerge_vvm_u64m1(vmax_i, vi, mgt, vlmax);
    }

    double maxbuf[vlmax];
    uint64_t idxbuf[vlmax];
    __riscv_vse64_v_f64m1(maxbuf, vmax, vlmax);
    __riscv_vse64_v_u64m1(idxbuf, vmax_i, vlmax);

    double max_e = 0.0;
    long long max_i = -1;
    for (size_t lane = 0; lane < vlmax; ++lane) {
        double val = maxbuf[lane];
        long long ii = (long long)idxbuf[lane];
        if (val > max_e) {
            max_e = val;
            max_i = ii;
        } else if (val == max_e && max_e > 0.0 && ii < max_i) {
            max_i = ii;
        }
    }

    if (out_max_i) *out_max_i = (max_e > 0.0) ? max_i : -1;
    return max_e * 0.5;
}
