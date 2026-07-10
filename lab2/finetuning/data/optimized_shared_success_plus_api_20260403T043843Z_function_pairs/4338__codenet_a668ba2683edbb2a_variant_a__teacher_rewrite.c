/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4338
 * Dataset record id: teacher::codenet_a668ba2683edbb2a_variant_a::grounded_direct_v1
 * sample_id: codenet_a668ba2683edbb2a_variant_a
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
double normalize_triplet_windows(const double *xy, int count, int stride, double scale, double *out) {
    if (!xy || !out || count <= 0 || stride < 6) {
        return 0.0;
    }

    double total = 0.0;
    for (int i = 0; i < count; ++i) {
        int base = i * stride;
        double v[6];

        for (int k = 0; k < 6; ++k) {
            v[k] = xy[base + k];
        }

        for (int p = 0; p < 2; ++p) {
            v[p * 2] -= v[4];
            v[p * 2 + 1] -= v[5];
        }

        double det = v[0] * v[3] - v[1] * v[2];
        double energy = 0.0;
        for (int k = 0; k < 4; ++k) {
            energy += v[k] * v[k];
        }

        double score = energy * scale;
        if (det < 0.0) {
            score += -det;
        } else {
            score -= 0.5 * det;
        }

        if (score < 0.0) {
            score = 0.0;
        }

        out[i] = score;
        total += score;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double normalize_triplet_windows(const double *xy, int count, int stride, double scale, double *out)
{
    if (!xy || !out || count <= 0 || stride < 6) {
        return 0.0;
    }

    const ptrdiff_t xy_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)count);
    vfloat64m1_t vtotal = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i + (int)vlmax <= count) {
        const double *base = xy + (ptrdiff_t)i * (ptrdiff_t)stride;
        vfloat64m1_t v0 = __riscv_vlse64_v_f64m1(base + 0, xy_stride, vlmax);
        vfloat64m1_t v1 = __riscv_vlse64_v_f64m1(base + 1, xy_stride, vlmax);
        vfloat64m1_t v2 = __riscv_vlse64_v_f64m1(base + 2, xy_stride, vlmax);
        vfloat64m1_t v3 = __riscv_vlse64_v_f64m1(base + 3, xy_stride, vlmax);
        vfloat64m1_t v4 = __riscv_vlse64_v_f64m1(base + 4, xy_stride, vlmax);
        vfloat64m1_t v5 = __riscv_vlse64_v_f64m1(base + 5, xy_stride, vlmax);

        v0 = __riscv_vfsub_vv_f64m1(v0, v4, vlmax);
        v1 = __riscv_vfsub_vv_f64m1(v1, v5, vlmax);
        v2 = __riscv_vfsub_vv_f64m1(v2, v4, vlmax);
        v3 = __riscv_vfsub_vv_f64m1(v3, v5, vlmax);

        vfloat64m1_t vdet = __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(v0, v3, vlmax),
                                                   __riscv_vfmul_vv_f64m1(v1, v2, vlmax), vlmax);

        vfloat64m1_t venergy = __riscv_vfmul_vv_f64m1(v0, v0, vlmax);
        venergy = __riscv_vfadd_vv_f64m1(venergy, __riscv_vfmul_vv_f64m1(v1, v1, vlmax), vlmax);
        venergy = __riscv_vfadd_vv_f64m1(venergy, __riscv_vfmul_vv_f64m1(v2, v2, vlmax), vlmax);
        venergy = __riscv_vfadd_vv_f64m1(venergy, __riscv_vfmul_vv_f64m1(v3, v3, vlmax), vlmax);

        vfloat64m1_t vscore = __riscv_vfmul_vf_f64m1(venergy, scale, vlmax);
        vbool64_t det_neg = __riscv_vmflt_vf_f64m1_b64(vdet, 0.0, vlmax);
        vfloat64m1_t score_neg = __riscv_vfsub_vv_f64m1(vscore, vdet, vlmax);
        vfloat64m1_t score_pos = __riscv_vfsub_vv_f64m1(vscore, __riscv_vfmul_vf_f64m1(vdet, 0.5, vlmax), vlmax);
        vscore = __riscv_vmerge_vvm_f64m1(score_pos, score_neg, det_neg, vlmax);

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vbool64_t score_neg_mask = __riscv_vmflt_vf_f64m1_b64(vscore, 0.0, vlmax);
        vscore = __riscv_vmerge_vvm_f64m1(vscore, vzero, score_neg_mask, vlmax);

        __riscv_vse64_v_f64m1(out + i, vscore, vlmax);
        vtotal = __riscv_vfadd_vv_f64m1(vtotal, vscore, vlmax);
        i += (int)vlmax;
    }

    int remaining = count - i;
    if (remaining) {
        size_t vl = vlmax;
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)remaining, vl);

        const double *base = xy + (ptrdiff_t)i * (ptrdiff_t)stride;
        vfloat64m1_t v0 = __riscv_vlse64_v_f64m1_m(m, base + 0, xy_stride, vl);
        vfloat64m1_t v1 = __riscv_vlse64_v_f64m1_m(m, base + 1, xy_stride, vl);
        vfloat64m1_t v2 = __riscv_vlse64_v_f64m1_m(m, base + 2, xy_stride, vl);
        vfloat64m1_t v3 = __riscv_vlse64_v_f64m1_m(m, base + 3, xy_stride, vl);
        vfloat64m1_t v4 = __riscv_vlse64_v_f64m1_m(m, base + 4, xy_stride, vl);
        vfloat64m1_t v5 = __riscv_vlse64_v_f64m1_m(m, base + 5, xy_stride, vl);

        v0 = __riscv_vmerge_vvm_f64m1(vzero, v0, m, vl);
        v1 = __riscv_vmerge_vvm_f64m1(vzero, v1, m, vl);
        v2 = __riscv_vmerge_vvm_f64m1(vzero, v2, m, vl);
        v3 = __riscv_vmerge_vvm_f64m1(vzero, v3, m, vl);
        v4 = __riscv_vmerge_vvm_f64m1(vzero, v4, m, vl);
        v5 = __riscv_vmerge_vvm_f64m1(vzero, v5, m, vl);

        v0 = __riscv_vfsub_vv_f64m1(v0, v4, vl);
        v1 = __riscv_vfsub_vv_f64m1(v1, v5, vl);
        v2 = __riscv_vfsub_vv_f64m1(v2, v4, vl);
        v3 = __riscv_vfsub_vv_f64m1(v3, v5, vl);

        vfloat64m1_t vdet = __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(v0, v3, vl),
                                                   __riscv_vfmul_vv_f64m1(v1, v2, vl), vl);

        vfloat64m1_t venergy = __riscv_vfmul_vv_f64m1(v0, v0, vl);
        venergy = __riscv_vfadd_vv_f64m1(venergy, __riscv_vfmul_vv_f64m1(v1, v1, vl), vl);
        venergy = __riscv_vfadd_vv_f64m1(venergy, __riscv_vfmul_vv_f64m1(v2, v2, vl), vl);
        venergy = __riscv_vfadd_vv_f64m1(venergy, __riscv_vfmul_vv_f64m1(v3, v3, vl), vl);

        vfloat64m1_t vscore = __riscv_vfmul_vf_f64m1(venergy, scale, vl);
        vbool64_t det_neg = __riscv_vmflt_vf_f64m1_b64(vdet, 0.0, vl);
        vfloat64m1_t score_neg = __riscv_vfsub_vv_f64m1(vscore, vdet, vl);
        vfloat64m1_t score_pos = __riscv_vfsub_vv_f64m1(vscore, __riscv_vfmul_vf_f64m1(vdet, 0.5, vl), vl);
        vscore = __riscv_vmerge_vvm_f64m1(score_pos, score_neg, det_neg, vl);

        vbool64_t score_neg_mask = __riscv_vmflt_vf_f64m1_b64(vscore, 0.0, vl);
        vscore = __riscv_vmerge_vvm_f64m1(vscore, vzero, score_neg_mask, vl);

        __riscv_vse64_v_f64m1_m(m, out + i, vscore, vl);
        vtotal = __riscv_vfadd_vv_f64m1(vtotal, vscore, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vtotal, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
