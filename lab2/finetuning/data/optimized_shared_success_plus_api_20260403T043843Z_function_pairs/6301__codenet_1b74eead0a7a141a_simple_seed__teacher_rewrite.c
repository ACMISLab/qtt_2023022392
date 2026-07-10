/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6301
 * Dataset record id: teacher::codenet_1b74eead0a7a141a_simple_seed::skeleton_first_v1
 * sample_id: codenet_1b74eead0a7a141a_simple_seed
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
int rvv_simple_seed_fp_v1(const long long *restrict keys,
                          const double *restrict weights,
                          int n,
                          long long t,
                          double k)
{
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        long long key = keys[i];
        long long gt = (key > t);
        long long q = key / t;
        long long r = key % t;
        long long cost = gt ? (q - (r == 0)) : 0;
        total += (double)cost * weights[i];
    }
    return total <= k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_simple_seed_fp_v1(const long long *restrict keys,
                          const double *restrict weights,
                          int n,
                          long long t,
                          double k)
{
    if (n <= 0) {
        return 0.0 <= k;
    }

    const size_t vl = __riscv_vsetvl_e64m1((size_t)n);

    const vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vl);
    const vfloat64m1_t vzero_f = __riscv_vfmv_v_f_f64m1(0.0, vl);
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    for (int i = 0; i < n; i += (int)vl) {
        const size_t remain = (size_t)(n - i);
        const vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remain, vl);

        vint64m1_t vkeys = __riscv_vle64_v_i64m1_m(m, (const int64_t *)(keys + i), vl);
        vkeys = __riscv_vmerge_vvm_i64m1(vzero_i, vkeys, m, vl);

        vfloat64m1_t vw = __riscv_vle64_v_f64m1_m(m, weights + i, vl);
        vw = __riscv_vmerge_vvm_f64m1(vzero_f, vw, m, vl);

        const vbool64_t mgt = __riscv_vmsgt_vx_i64m1_b64(vkeys, t, vl);
        const vint64m1_t vq = __riscv_vdiv_vx_i64m1(vkeys, t, vl);
        const vint64m1_t vr = __riscv_vrem_vx_i64m1(vkeys, t, vl);
        const vbool64_t mr0 = __riscv_vmseq_vx_i64m1_b64(vr, 0, vl);

        const vint64m1_t vdec = __riscv_vmerge_vxm_i64m1(vzero_i, 1, mr0, vl);
        const vint64m1_t vcost_gt = __riscv_vsub_vv_i64m1(vq, vdec, vl);
        const vint64m1_t vcost = __riscv_vmerge_vvm_i64m1(vzero_i, vcost_gt, mgt, vl);

        const vfloat64m1_t vcost_f = __riscv_vfcvt_f_x_v_f64m1(vcost, vl);
        vacc = __riscv_vfmacc_vv_f64m1(vacc, vcost_f, vw, vl);
    }

    vfloat64m1_t vtot = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero_f, vl);
    double total = __riscv_vfmv_f_s_f64m1_f64(vtot);
    return total <= k;
}
