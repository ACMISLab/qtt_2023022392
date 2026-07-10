/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2984
 * Dataset record id: teacher::codenet_6eaec7b9a0055275_variant_a::grounded_direct_v1
 * sample_id: codenet_6eaec7b9a0055275_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
double point_chain_step_reduce(const double *x, const double *y, int n, int step, double xp, double yp, double gate, double *work) {
    if (!x || !y || !work || n <= 1 || step <= 0) {
        return 0.0;
    }

    for (int i = 0; i < n; ++i) {
        int k = i << 1;
        work[k] = x[i] - xp;
        work[k + 1] = y[i] - yp;
    }

    double rot_sum = 0.0;
    int updates = 0;

    for (int i = 0; i + step < n; i += step) {
        int a = i << 1;
        int b = (i + step) << 1;

        double cross = work[a] * work[b + 1] - work[a + 1] * work[b];
        double manhattan = (work[a] >= 0.0 ? work[a] : -work[a]) +
                           (work[a + 1] >= 0.0 ? work[a + 1] : -work[a + 1]);

        if (cross > gate) {
            rot_sum += cross / (1.0 + manhattan);
            ++updates;
        } else if (cross < -gate) {
            rot_sum += cross * (1.0 + 0.25 * manhattan);
            ++updates;
        } else {
            rot_sum += 0.5 * cross;
        }
    }

    if (updates == 0) {
        return rot_sum;
    }
    return rot_sum / (double)updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double point_chain_step_reduce(const double *x, const double *y, int n, int step, double xp, double yp, double gate, double *work)
{
    if (!x || !y || !work || n <= 1 || step <= 0) {
        return 0.0;
    }

    int i = 0;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t wx = __riscv_vfsub_vf_f64m1(vx, xp, vl);
        vfloat64m1_t wy = __riscv_vfsub_vf_f64m1(vy, yp, vl);
        __riscv_vsse64_v_f64m1(work + ((size_t)i << 1), (ptrdiff_t)(2 * (int)sizeof(double)), wx, vl);
        __riscv_vsse64_v_f64m1(work + (((size_t)i << 1) + 1), (ptrdiff_t)(2 * (int)sizeof(double)), wy, vl);
        i += (int)vl;
    }

    double rot_sum = 0.0;
    int updates = 0;

    if (step < n) {
        const int last_i = n - step - 1;
        const ptrdiff_t stride = (ptrdiff_t)(2 * (ptrdiff_t)step * (ptrdiff_t)sizeof(double));
        const double neg_gate = -gate;

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        vfloat64m1_t v_rot = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vuint64m1_t v_upd = __riscv_vmv_v_x_u64m1(0, vlmax);

        i = 0;
        while (i <= last_i) {
            int remaining = (last_i - i) / step + 1;
            size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

            const double *w0 = work + ((size_t)i << 1);
            vfloat64m1_t wx0 = __riscv_vlse64_v_f64m1(w0, stride, vl);
            vfloat64m1_t wy0 = __riscv_vlse64_v_f64m1(w0 + 1, stride, vl);

            const double *w1 = w0 + (size_t)(2 * step);
            vfloat64m1_t wx1 = __riscv_vlse64_v_f64m1(w1, stride, vl);
            vfloat64m1_t wy1 = __riscv_vlse64_v_f64m1(w1 + 1, stride, vl);

            vfloat64m1_t cross = __riscv_vfsub_vv_f64m1(
                __riscv_vfmul_vv_f64m1(wx0, wy1, vl), __riscv_vfmul_vv_f64m1(wy0, wx1, vl), vl);
            vfloat64m1_t manhattan = __riscv_vfadd_vv_f64m1(
                __riscv_vfabs_v_f64m1(wx0, vl), __riscv_vfabs_v_f64m1(wy0, vl), vl);

            vfloat64m1_t contrib = __riscv_vfmul_vf_f64m1(cross, 0.5, vl);

            vbool64_t mpos = __riscv_vmfgt_vf_f64m1_b64(cross, gate, vl);
            vfloat64m1_t term_pos = __riscv_vfdiv_vv_f64m1(
                cross, __riscv_vfadd_vf_f64m1(manhattan, 1.0, vl), vl);
            contrib = __riscv_vmerge_vvm_f64m1(contrib, term_pos, mpos, vl);

            vbool64_t mneg = __riscv_vmflt_vf_f64m1_b64(cross, neg_gate, vl);
            vfloat64m1_t term_neg = __riscv_vfmul_vv_f64m1(
                cross,
                __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(manhattan, 0.25, vl), 1.0, vl),
                vl);
            contrib = __riscv_vmerge_vvm_f64m1(contrib, term_neg, mneg, vl);

            v_rot = __riscv_vfadd_vv_f64m1(v_rot, contrib, vl);

            vbool64_t mupd = __riscv_vmor_mm_b64(mpos, mneg, vl);
            vuint64m1_t inc = __riscv_vmv_v_x_u64m1(0, vl);
            inc = __riscv_vmerge_vxm_u64m1(inc, 1, mupd, vl);
            v_upd = __riscv_vadd_vv_u64m1(v_upd, inc, vl);

            i += step * (int)vl;
        }

        vfloat64m1_t v_rot_red =
            __riscv_vfredusum_vs_f64m1_f64m1(v_rot, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
        rot_sum = __riscv_vfmv_f_s_f64m1_f64(v_rot_red);

        vuint64m1_t v_upd_red =
            __riscv_vredsum_vs_u64m1_u64m1(v_upd, __riscv_vmv_v_x_u64m1(0, 1), vlmax);
        updates = (int)__riscv_vmv_x_s_u64m1_u64(v_upd_red);
    }

    if (updates == 0) {
        return rot_sum;
    }
    return rot_sum / (double)updates;
}
