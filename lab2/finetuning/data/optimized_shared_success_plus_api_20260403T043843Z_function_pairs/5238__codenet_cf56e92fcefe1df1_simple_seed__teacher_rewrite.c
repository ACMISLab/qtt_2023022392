/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5238
 * Dataset record id: teacher::codenet_cf56e92fcefe1df1_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf56e92fcefe1df1_simple_seed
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
double select_min_ratio_candidate(const double *x, const double *fx, int n) {
    if (n <= 0) return 0.0;
    double best_x = x[0];
    double f0 = fx[0];
    double d0 = f0 + (f0 == 0.0) * 1e-300;
    double best = best_x / d0;
    for (int i = 1; i < n; ++i) {
        double xi = x[i];
        double fi = fx[i];
        double di = fi + (fi == 0.0) * 1e-300;
        double r = xi / di;
        if (r < best) {
            best = r;
            best_x = xi;
        }
    }
    return best_x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double select_min_ratio_candidate(const double *x, const double *fx, int n)
{
    if (n <= 0) return 0.0;

    double best_x0 = x[0];
    double f0 = fx[0];
    double d0 = f0 + (f0 == 0.0) * 1e-300;
    double best0 = best_x0 / d0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vbest_ratio = __riscv_vfmv_v_f_f64m1(best0, vlmax);
    vfloat64m1_t vbest_x = __riscv_vfmv_v_f_f64m1(best_x0, vlmax);
    vuint64m1_t vbest_idx = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vfx = __riscv_vle64_v_f64m1(fx + i, vl);

        vbool64_t mz = __riscv_vmfeq_vf_f64m1_b64(vfx, 0.0, vl);
        vfloat64m1_t vden = __riscv_vfadd_vf_f64m1_mu(mz, vfx, vfx, 1e-300, vl);
        vfloat64m1_t vr = __riscv_vfdiv_vv_f64m1(vx, vden, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vidx = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);

        vbool64_t mlt = __riscv_vmflt_vv_f64m1_b64(vr, vbest_ratio, vl);
        vbool64_t meq = __riscv_vmfeq_vv_f64m1_b64(vr, vbest_ratio, vl);
        vbool64_t midx_lt = __riscv_vmsltu_vv_u64m1_b64(vidx, vbest_idx, vl);
        vbool64_t mtie = __riscv_vmand_mm_b64(meq, midx_lt, vl);
        vbool64_t mup = __riscv_vmor_mm_b64(mlt, mtie, vl);

        vbest_ratio = __riscv_vfadd_vf_f64m1_mu(mup, vbest_ratio, vr, 0.0, vl);
        vbest_x = __riscv_vfadd_vf_f64m1_mu(mup, vbest_x, vx, 0.0, vl);
        vbest_idx = __riscv_vadd_vx_u64m1_mu(mup, vbest_idx, vidx, 0, vl);

        i += (int)vl;
    }

    size_t vlred = vlmax;
    while (vlred > 1) {
        size_t offset = (vlred + 1) >> 1;
        size_t pairs = vlred - offset;
        if (pairs == 0) {
            break;
        }

        vfloat64m1_t vratio2 = __riscv_vslidedown_vx_f64m1(vbest_ratio, offset, vlred);
        vfloat64m1_t vx2 = __riscv_vslidedown_vx_f64m1(vbest_x, offset, vlred);
        vuint64m1_t vidx2 = __riscv_vslidedown_vx_u64m1(vbest_idx, offset, vlred);

        vbool64_t mlt = __riscv_vmflt_vv_f64m1_b64(vratio2, vbest_ratio, pairs);
        vbool64_t meq = __riscv_vmfeq_vv_f64m1_b64(vratio2, vbest_ratio, pairs);
        vbool64_t midx_lt = __riscv_vmsltu_vv_u64m1_b64(vidx2, vbest_idx, pairs);
        vbool64_t mtie = __riscv_vmand_mm_b64(meq, midx_lt, pairs);
        vbool64_t mup = __riscv_vmor_mm_b64(mlt, mtie, pairs);

        vbest_ratio = __riscv_vfadd_vf_f64m1_mu(mup, vbest_ratio, vratio2, 0.0, pairs);
        vbest_x = __riscv_vfadd_vf_f64m1_mu(mup, vbest_x, vx2, 0.0, pairs);
        vbest_idx = __riscv_vadd_vx_u64m1_mu(mup, vbest_idx, vidx2, 0, pairs);

        vlred = offset;
    }

    return __riscv_vfmv_f_s_f64m1_f64(vbest_x);
}
