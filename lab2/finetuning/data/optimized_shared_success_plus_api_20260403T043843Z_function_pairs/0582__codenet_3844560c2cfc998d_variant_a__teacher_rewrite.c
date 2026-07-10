/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0582
 * Dataset record id: teacher::codenet_3844560c2cfc998d_variant_a::skeleton_first_v1
 * sample_id: codenet_3844560c2cfc998d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reduce_strided_observations(const double *obs_xy,
                                int obs_stride,
                                const double *weight,
                                int count,
                                const double *centers_xy,
                                int k,
                                double gate,
                                double *cluster_weight_sum,
                                double *cluster_mean_r2)
{
    int assigned = 0;

    if (!obs_xy || !centers_xy || !cluster_weight_sum || !cluster_mean_r2 ||
        count <= 0 || k <= 0 || obs_stride < 2) {
        return 0;
    }

    for (int c = 0; c < k; ++c) {
        cluster_weight_sum[c] = 0.0;
        cluster_mean_r2[c] = 0.0;
    }

    for (int i = 0; i < count; ++i) {
        const double *p = obs_xy + (long long)i * obs_stride;
        double x = p[0];
        double y = p[1];
        double r2 = x * x + y * y;
        double w = weight ? weight[i] : 1.0;

        int best = 0;
        double dx0 = x - centers_xy[0];
        double dy0 = y - centers_xy[1];
        double best_d2 = dx0 * dx0 + dy0 * dy0;

        for (int c = 1; c < k; ++c) {
            double dx = x - centers_xy[2 * c];
            double dy = y - centers_xy[2 * c + 1];
            double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best = c;
            }
        }

        if (best_d2 <= gate * (1.0 + r2)) {
            double eff_w = (w > 0.0) ? w : 0.0;
            cluster_weight_sum[best] += eff_w;
            cluster_mean_r2[best] += eff_w * r2;
            if (eff_w > 0.0) {
                ++assigned;
            }
        } else if (w > 0.0) {
            double soft_w = 0.1 * w;
            cluster_weight_sum[best] += soft_w;
            cluster_mean_r2[best] += soft_w * r2;
        }
    }

    for (int c = 0; c < k; ++c) {
        if (cluster_weight_sum[c] > 0.0) {
            cluster_mean_r2[c] /= cluster_weight_sum[c];
        }
    }

    return assigned;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_observations(const double *obs_xy, int obs_stride, const double *weight, int count, const double *centers_xy, int k, double gate, double *cluster_weight_sum, double *cluster_mean_r2)
{
    int assigned = 0;

    if (!obs_xy || !centers_xy || !cluster_weight_sum || !cluster_mean_r2 ||
        count <= 0 || k <= 0 || obs_stride < 2) {
        return 0;
    }

    for (int c = 0; c < k; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(k - c));
        vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(cluster_weight_sum + c, vz, vl);
        __riscv_vse64_v_f64m1(cluster_mean_r2 + c, vz, vl);
        c += (int)vl;
    }

    for (int i = 0; i < count; ++i) {
        const double *p = obs_xy + (long long)i * (long long)obs_stride;
        double x = p[0];
        double y = p[1];
        double r2 = x * x + y * y;
        double w = weight ? weight[i] : 1.0;

        int best = 0;
        double dx0 = x - centers_xy[0];
        double dy0 = y - centers_xy[1];
        double best_d2 = dx0 * dx0 + dy0 * dy0;

        for (int c = 1; c < k; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(k - c));

            const double *cx_base = centers_xy + 2LL * (long long)c;
            const double *cy_base = cx_base + 1;

            vfloat64m1_t vcx = __riscv_vlse64_v_f64m1(cx_base, (ptrdiff_t)16, vl);
            vfloat64m1_t vcy = __riscv_vlse64_v_f64m1(cy_base, (ptrdiff_t)16, vl);

            vfloat64m1_t vdx = __riscv_vfsub_vf_f64m1(vcx, x, vl);
            vfloat64m1_t vdy = __riscv_vfsub_vf_f64m1(vcy, y, vl);

            vfloat64m1_t vdx2 = __riscv_vfmul_vv_f64m1(vdx, vdx, vl);
            vfloat64m1_t vdy2 = __riscv_vfmul_vv_f64m1(vdy, vdy, vl);
            vfloat64m1_t vd2 = __riscv_vfadd_vv_f64m1(vdx2, vdy2, vl);

            vfloat64m1_t vminv = __riscv_vfredmin_vs_f64m1_f64m1(vd2, __riscv_vfmv_v_f_f64m1(best_d2, vl), vl);
            double vmin = __riscv_vfmv_f_s_f64m1_f64(vminv);
            if (vmin < best_d2) {
                vbool64_t mmin = __riscv_vmfeq_vf_f64m1_b64(vd2, vmin, vl);
                long lane = __riscv_vfirst_m_b64(mmin, vl);
                if (lane >= 0) {
                    best_d2 = vmin;
                    best = c + (int)lane;
                }
            }

            c += (int)vl;
        }

        if (best_d2 <= gate * (1.0 + r2)) {
            double eff_w = (w > 0.0) ? w : 0.0;
            cluster_weight_sum[best] += eff_w;
            cluster_mean_r2[best] += eff_w * r2;
            if (eff_w > 0.0) {
                ++assigned;
            }
        } else if (w > 0.0) {
            double soft_w = 0.1 * w;
            cluster_weight_sum[best] += soft_w;
            cluster_mean_r2[best] += soft_w * r2;
        }
    }

    for (int c = 0; c < k; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(k - c));
        vfloat64m1_t vw = __riscv_vle64_v_f64m1(cluster_weight_sum + c, vl);
        vfloat64m1_t vm = __riscv_vle64_v_f64m1(cluster_mean_r2 + c, vl);
        vbool64_t mpos = __riscv_vmfgt_vf_f64m1_b64(vw, 0.0, vl);
        vfloat64m1_t vdiv = __riscv_vfdiv_vv_f64m1(vm, vw, vl);
        vm = __riscv_vmerge_vvm_f64m1(vm, vdiv, mpos, vl);
        __riscv_vse64_v_f64m1(cluster_mean_r2 + c, vm, vl);
        c += (int)vl;
    }

    return assigned;
}
