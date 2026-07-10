/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1326
 * Dataset record id: teacher::codenet_2f64ee1cb4f3f3ff_variant_a::grounded_direct_v1
 * sample_id: codenet_2f64ee1cb4f3f3ff_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int count_strided_quad_sums(const int *src, int n, int stride, int target, int *score, int score_len) {
    int i;
    int matches = 0;
    int deviation_sum = 0;

    if (src == 0 || score == 0 || n <= 0 || stride <= 0 || score_len <= 0) {
        return 0;
    }

    for (i = 0; i < score_len; ++i) {
        score[i] = 0;
    }

    for (i = 0; i + 3 * stride < n; ++i) {
        const int *p = src + i;
        int sum = p[0] + p[stride] + p[2 * stride] + p[3 * stride];
        int diff = sum - target;
        int bucket = i % score_len;

        if (diff == 0) {
            matches++;
            score[bucket] += 1;
        } else if (diff < 0) {
            score[bucket] += -diff;
            deviation_sum += -diff;
        } else {
            score[bucket] -= diff;
            deviation_sum += diff;
        }
    }

    score[0] += deviation_sum;
    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_sums(const int *src, int n, int stride, int target, int *score, int score_len)
{
    if (src == 0 || score == 0 || n <= 0 || stride <= 0 || score_len <= 0) {
        return 0;
    }

    int matches = 0;
    int deviation_sum = 0;

    for (int i = 0; i < score_len; ++i) {
        score[i] = 0;
    }

    int limit = n - 3 * stride;
    if (limit <= 0) {
        score[0] += deviation_sum;
        return matches;
    }

    const int32_t *base = (const int32_t *)src;
    int32_t *score32 = (int32_t *)score;

    size_t vl = __riscv_vsetvl_e32m1((size_t)limit);
    if (vl > (size_t)score_len) vl = (size_t)score_len;

    const size_t vl_u = vl;
    if (vl_u >= 2) {
        const int vec_end = (limit / (int)vl_u) * (int)vl_u;

        vint32m1_t match_acc = __riscv_vmv_v_x_i32m1(0, vl_u);
        vint32m1_t dev_acc = __riscv_vmv_v_x_i32m1(0, vl_u);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_u);
        const vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vid_v_u32m1(vl_u));

        int bucket_start = 0;

        for (int i = 0; i < vec_end; i += (int)vl_u) {
            vint32m1_t v0 = __riscv_vle32_v_i32m1(base + i, vl_u);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(base + i + stride, vl_u);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(base + i + 2 * stride, vl_u);
            vint32m1_t v3 = __riscv_vle32_v_i32m1(base + i + 3 * stride, vl_u);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl_u), __riscv_vadd_vv_i32m1(v2, v3, vl_u), vl_u);
            vint32m1_t diff = __riscv_vsub_vx_i32m1(sum, (int32_t)target, vl_u);

            vbool32_t eq0 = __riscv_vmseq_vx_i32m1_b32(diff, 0, vl_u);
            vint32m1_t neg = __riscv_vneg_v_i32m1(diff, vl_u);
            vint32m1_t absd = __riscv_vmax_vv_i32m1(diff, neg, vl_u);

            match_acc = __riscv_vadd_vv_i32m1(match_acc, __riscv_vmerge_vxm_i32m1(vzero, 1, eq0, vl_u), vl_u);
            dev_acc = __riscv_vadd_vv_i32m1(dev_acc, absd, vl_u);

            vint32m1_t update = __riscv_vmerge_vxm_i32m1(neg, 1, eq0, vl_u);

            vint32m1_t bucket = __riscv_vadd_vx_i32m1(vid, bucket_start, vl_u);
            vint32m1_t bucket_minus = __riscv_vsub_vx_i32m1(bucket, score_len, vl_u);
            vbool32_t bucket_lt = __riscv_vmslt_vx_i32m1_b32(bucket, score_len, vl_u);
            bucket = __riscv_vmerge_vvm_i32m1(bucket_minus, bucket, bucket_lt, vl_u);

            vuint32m1_t off = __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(bucket), (uint32_t)sizeof(int), vl_u);
            vint32m1_t cur = __riscv_vloxei32_v_i32m1((const int32_t *)score32, off, vl_u);
            vint32m1_t next = __riscv_vadd_vv_i32m1(cur, update, vl_u);
            __riscv_vsoxei32_v_i32m1(score32, off, next, vl_u);

            bucket_start += (int)vl_u;
            if (bucket_start >= score_len) bucket_start -= score_len;
        }

        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(match_acc, __riscv_vmv_v_x_i32m1(0, vl_u), vl_u), (size_t)1);
        matches = (int)tmp;

        tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(dev_acc, __riscv_vmv_v_x_i32m1(0, vl_u), vl_u), (size_t)1);
        deviation_sum = (int)tmp;

        for (int i = vec_end; i < limit; ++i) {
            const int *p = src + i;
            int sum = p[0] + p[stride] + p[2 * stride] + p[3 * stride];
            int diff = sum - target;
            int bucket = i % score_len;

            if (diff == 0) {
                matches += 1;
                score[bucket] += 1;
            } else {
                score[bucket] -= diff;
                deviation_sum += (diff < 0) ? -diff : diff;
            }
        }
    } else {
        for (int i = 0; i < limit; ++i) {
            const int *p = src + i;
            int sum = p[0] + p[stride] + p[2 * stride] + p[3 * stride];
            int diff = sum - target;
            int bucket = i % score_len;

            if (diff == 0) {
                matches += 1;
                score[bucket] += 1;
            } else {
                score[bucket] -= diff;
                deviation_sum += (diff < 0) ? -diff : diff;
            }
        }
    }

    score[0] += deviation_sum;
    return matches;
}
