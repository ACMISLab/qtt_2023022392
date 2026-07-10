/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7051
 * Dataset record id: teacher::codenet_b9a92cf8db8e0dd4_simple_seed::grounded_direct_v1
 * sample_id: codenet_b9a92cf8db8e0dd4_simple_seed
 * split: val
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
_Bool f(double now, int since, int T, const double *restrict lm) {
    _Bool ok = 1;
    for (int tm = since; tm <= T; ++tm) {
        if (ok) {
            if (lm[tm] < now) {
                ok = 0;
            } else {
                now -= 0.5;
            }
        }
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool f(double now, int since, int T, const double *restrict lm)
{
    if (since > T) {
        return 1;
    }

    int n = T - since + 1;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vor_acc = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vid = __riscv_vadd_vx_u64m1(vid, (uint64_t)(unsigned)i, vl);
        vfloat64m1_t vidx = __riscv_vfcvt_f_xu_v_f64m1(vid, vl);
        vidx = __riscv_vfmul_vf_f64m1(vidx, 0.5, vl);

        vfloat64m1_t vnow = __riscv_vfmv_v_f_f64m1(now, vl);
        vfloat64m1_t vthresh = __riscv_vfsub_vv_f64m1(vnow, vidx, vl);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(lm + since + i, vl);

        vbool64_t vbad = __riscv_vmflt_vv_f64m1_b64(vx, vthresh, vl);
        vuint64m1_t vflag = __riscv_vmerge_vxm_u64m1(__riscv_vmv_v_x_u64m1(0, vl), 1, vbad, vl);
        vor_acc = __riscv_vor_vv_u64m1(vor_acc, vflag, vl);

        i += (int)vl;
    }

    vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vor_acc, vinit, vlmax);
    unsigned long long any = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vred);
    return any ? 0 : 1;
}
