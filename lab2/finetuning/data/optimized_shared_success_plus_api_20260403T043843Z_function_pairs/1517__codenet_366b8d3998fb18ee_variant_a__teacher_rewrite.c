/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1517
 * Dataset record id: teacher::codenet_366b8d3998fb18ee_variant_a::grounded_direct_v1
 * sample_id: codenet_366b8d3998fb18ee_variant_a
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
int select_stride_centroid(const double *samples, int sample_len,
                           const double *centroids, int centroid_count,
                           int centroid_len, int stride, double miss_penalty)
{
    if (!samples || !centroids || sample_len <= 0 || centroid_count <= 0 || centroid_len <= 0 || stride <= 0) {
        return -1;
    }

    int best_index = -1;
    double best_score = 0.0;

    for (int c = 0; c < centroid_count; ++c) {
        const double *center = centroids + (c * centroid_len);
        double score = 0.0;
        int used = 0;

        for (int j = 0, pos = 0; j < centroid_len; ++j, pos += stride) {
            if (pos >= sample_len) {
                break;
            }

            double d = samples[pos] - center[j];
            double e = d * d;
            if (e > miss_penalty) {
                score += e + 0.5 * miss_penalty;
            } else {
                score += e;
            }
            used++;
        }

        score += (double)(centroid_len - used) * miss_penalty;

        if (best_index < 0 || score < best_score) {
            best_score = score;
            best_index = c;
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_centroid(const double *samples, int sample_len, const double *centroids, int centroid_count, int centroid_len, int stride,
                           double miss_penalty)
{
    if (!samples || !centroids || sample_len <= 0 || centroid_count <= 0 || centroid_len <= 0 || stride <= 0) {
        return -1;
    }

    int best_index = -1;
    double best_score = 0.0;

    const double half_miss = 0.5 * miss_penalty;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    for (int c = 0; c < centroid_count; ++c) {
        const double *center = centroids + ((ptrdiff_t)c * (ptrdiff_t)centroid_len);

        int used = (sample_len - 1) / stride + 1;
        if (used > centroid_len) {
            used = centroid_len;
        }

        const size_t vl = __riscv_vsetvl_e64m1((size_t)used);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

        int j = 0;
        for (; j + (int)vl <= used; j += (int)vl) {
            const ptrdiff_t s_index = (ptrdiff_t)j * (ptrdiff_t)stride;
            const vfloat64m1_t vs = __riscv_vlse64_v_f64m1(samples + s_index, byte_stride, vl);
            const vfloat64m1_t vc = __riscv_vle64_v_f64m1(center + j, vl);

            const vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vs, vc, vl);
            const vfloat64m1_t ve = __riscv_vfmul_vv_f64m1(vd, vd, vl);

            const vbool64_t m = __riscv_vmfgt_vf_f64m1_b64(ve, miss_penalty, vl);
            const vfloat64m1_t ve_pen = __riscv_vfadd_vf_f64m1(ve, half_miss, vl);
            const vfloat64m1_t vterm = __riscv_vmerge_vvm_f64m1(ve, ve_pen, m, vl);

            vacc = __riscv_vfadd_vv_f64m1(vacc, vterm, vl);
        }

        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        const vfloat64m1_t vrsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        double score = __riscv_vfmv_f_s_f64m1_f64(vrsum);

        for (; j < used; ++j) {
            const ptrdiff_t pos = (ptrdiff_t)j * (ptrdiff_t)stride;
            const double d = samples[pos] - center[j];
            const double e = d * d;
            if (e > miss_penalty) {
                score += e + half_miss;
            } else {
                score += e;
            }
        }

        score += (double)(centroid_len - used) * miss_penalty;

        if (best_index < 0 || score < best_score) {
            best_score = score;
            best_index = c;
        }
    }

    return best_index;
}
