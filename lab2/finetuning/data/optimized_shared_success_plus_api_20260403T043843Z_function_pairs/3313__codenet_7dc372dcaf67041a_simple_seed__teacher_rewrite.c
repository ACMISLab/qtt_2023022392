/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3313
 * Dataset record id: teacher::codenet_7dc372dcaf67041a_simple_seed::grounded_direct_v1
 * sample_id: codenet_7dc372dcaf67041a_simple_seed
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
long long rvv_simple_seed_fp_v1(const double *restrict a, int A, double *restrict pingjun_out)
{
    if (A <= 0) {
        if (pingjun_out) *pingjun_out = 0.0;
        return 0;
    }

    double sum = 0.0;
    for (int i = 1; i <= A; ++i) {
        sum += a[i];
    }

    double pingjun = sum / (double)A;

    long long pos = 0;
    for (int i = 1; i <= A; ++i) {
        long long cand = (a[i] != a[i - 1]) ? (long long)i : 0LL;
        pos = (cand > pos) ? cand : pos;
    }

    if (pingjun_out) *pingjun_out = pingjun;
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long rvv_simple_seed_fp_v1(const double *restrict a, int A, double *restrict pingjun_out)
{
    if (A <= 0) {
        if (pingjun_out)
            *pingjun_out = 0.0;
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)A);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vuint64m1_t vmaxpos = __riscv_vmv_v_x_u64m1(0, vlmax);

    double prev = a[0];
    for (int i = 1; i <= A; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(A - i + 1));
        vfloat64m1_t vcur = __riscv_vle64_v_f64m1(a + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vcur, vl);

        vfloat64m1_t vprev = __riscv_vfslide1up_vf_f64m1(vcur, prev, vl);
        vbool64_t mdiff = __riscv_vmfne_vv_f64m1_b64(vcur, vprev, vl);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vidx = __riscv_vadd_vx_u64m1(vid, (unsigned long)i, vl);
        vmaxpos = __riscv_vmaxu_vv_u64m1_m(mdiff, vmaxpos, vidx, vl);

        prev = a[i + (int)vl - 1];
        i += (int)vl;
    }

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vacc, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vred);

    double pingjun = sum / (double)A;

    vuint64m1_t vzerop = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vpos = __riscv_vredmaxu_vs_u64m1_u64m1(vmaxpos, vzerop, vlmax);
    long long pos = (long long)__riscv_vmv_x_s_u64m1_u64(vpos);

    if (pingjun_out)
        *pingjun_out = pingjun;
    return pos;
}
