/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0603
 * Dataset record id: teacher::codenet_164de33ccf621305_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_164de33ccf621305_variant_a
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
double accumulate_strided_turn_penalty(const double *xy, int n, int stride, double decay)
{
    if (xy == 0 || n < 3) return 0.0;
    if (stride < 1) stride = 1;
    if (decay < 0.0) decay = 0.0;
    if (decay > 0.95) decay = 0.95;

    int prev = 0;
    int cur = stride;
    if (cur >= n) return 0.0;

    double prev_dx = xy[cur * 2] - xy[prev * 2];
    double prev_dy = xy[cur * 2 + 1] - xy[prev * 2 + 1];
    double weight = 1.0;
    double score = 0.0;
    int hits = 0;

    for (int next = cur + stride; next < n; next += stride) {
        double dx = xy[next * 2] - xy[cur * 2];
        double dy = xy[next * 2 + 1] - xy[cur * 2 + 1];

        double cross = prev_dx * dy - prev_dy * dx;
        double dot = prev_dx * dx + prev_dy * dy;
        double norm = prev_dx * prev_dx + prev_dy * prev_dy + dx * dx + dy * dy + 1e-12;
        double turn = cross / norm;

        if (dot < 0.0) turn *= 1.6;

        if (turn > 0.2) {
            score += turn * weight;
            hits++;
        } else if (turn < -0.2) {
            score -= turn * weight;
            hits++;
        }

        weight *= (1.0 - decay);
        if (weight < 0.05) weight = 0.05;

        prev_dx = dx;
        prev_dy = dy;
        cur = next;
    }

    if (hits == 0) return 0.0;
    return score / (double)hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_strided_turn_penalty(const double *xy, int n, int stride, double decay)
{
    if (xy == 0 || n < 3) return 0.0;
    if (stride < 1) stride = 1;
    if (decay < 0.0) decay = 0.0;
    if (decay > 0.95) decay = 0.95;

    double weight = 1.0;
    double score = 0.0;
    int hits = 0;
    const double one_minus_decay = 1.0 - decay;
    const ptrdiff_t point_stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)(2 * (ptrdiff_t)sizeof(double));

    int last_point = (n - 1) / stride;
    if (last_point < 2) return 0.0;
    int j = 1;
    int last_j = last_point - 1;
    while (j <= last_j) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(last_j - j + 1));

        ptrdiff_t idx_jm1 = (ptrdiff_t)(j - 1) * (ptrdiff_t)stride * 2;
        ptrdiff_t idx_j = (ptrdiff_t)j * (ptrdiff_t)stride * 2;
        ptrdiff_t idx_jp1 = (ptrdiff_t)(j + 1) * (ptrdiff_t)stride * 2;

        const double *p_jm1 = xy + idx_jm1;
        const double *p_j = xy + idx_j;
        const double *p_jp1 = xy + idx_jp1;

        vfloat64m1_t xjm1 = __riscv_vlse64_v_f64m1(p_jm1, point_stride_bytes, vl);
        vfloat64m1_t yjm1 = __riscv_vlse64_v_f64m1(p_jm1 + 1, point_stride_bytes, vl);
        vfloat64m1_t xj = __riscv_vlse64_v_f64m1(p_j, point_stride_bytes, vl);
        vfloat64m1_t yj = __riscv_vlse64_v_f64m1(p_j + 1, point_stride_bytes, vl);
        vfloat64m1_t xjp1 = __riscv_vlse64_v_f64m1(p_jp1, point_stride_bytes, vl);
        vfloat64m1_t yjp1 = __riscv_vlse64_v_f64m1(p_jp1 + 1, point_stride_bytes, vl);

        vfloat64m1_t prev_dx = __riscv_vfsub_vv_f64m1(xj, xjm1, vl);
        vfloat64m1_t prev_dy = __riscv_vfsub_vv_f64m1(yj, yjm1, vl);
        vfloat64m1_t dx = __riscv_vfsub_vv_f64m1(xjp1, xj, vl);
        vfloat64m1_t dy = __riscv_vfsub_vv_f64m1(yjp1, yj, vl);

        vfloat64m1_t cross = __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(prev_dx, dy, vl),
                                                    __riscv_vfmul_vv_f64m1(prev_dy, dx, vl), vl);
        vfloat64m1_t dot = __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(prev_dx, dx, vl),
                                                  __riscv_vfmul_vv_f64m1(prev_dy, dy, vl), vl);

        vfloat64m1_t norm = __riscv_vfmul_vv_f64m1(prev_dx, prev_dx, vl);
        norm = __riscv_vfadd_vv_f64m1(norm, __riscv_vfmul_vv_f64m1(prev_dy, prev_dy, vl), vl);
        norm = __riscv_vfadd_vv_f64m1(norm, __riscv_vfmul_vv_f64m1(dx, dx, vl), vl);
        norm = __riscv_vfadd_vv_f64m1(norm, __riscv_vfmul_vv_f64m1(dy, dy, vl), vl);
        norm = __riscv_vfadd_vf_f64m1(norm, 1e-12, vl);

        vfloat64m1_t turn = __riscv_vfdiv_vv_f64m1(cross, norm, vl);
        vbool64_t m_dot_neg = __riscv_vmflt_vf_f64m1_b64(dot, 0.0, vl);
        vfloat64m1_t turn_scaled = __riscv_vfmul_vf_f64m1(turn, 1.6, vl);
        turn = __riscv_vmerge_vvm_f64m1(turn, turn_scaled, m_dot_neg, vl);

        vfloat64m1_t tcur = turn;
        for (size_t k = 0; k < vl; ++k) {
            double t0 = __riscv_vfmv_f_s_f64m1_f64(tcur);
            if (t0 > 0.2) {
                score += t0 * weight;
                hits++;
            } else if (t0 < -0.2) {
                score -= t0 * weight;
                hits++;
            }

            weight *= one_minus_decay;
            if (weight < 0.05) weight = 0.05;
            tcur = __riscv_vslidedown_vx_f64m1(tcur, 1, vl);
        }

        j += (int)vl;
    }

    if (hits == 0) return 0.0;
    return score / (double)hits;
}
