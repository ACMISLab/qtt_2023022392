/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0467
 * Dataset record id: teacher::codenet_0c6e13330f4420d3_variant_a::grounded_direct_v1
 * sample_id: codenet_0c6e13330f4420d3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long bucketed_stride_reduce(
    const int *x,
    int length,
    int stride,
    int bucket_count,
    int cutoff,
    long *bucket_sum,
    int *bucket_cnt)
{
    int i;
    long score = 0;

    if (!x || !bucket_sum || !bucket_cnt || length <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    for (i = 0; i < bucket_count; ++i) {
        bucket_sum[i] = 0;
        bucket_cnt[i] = 0;
    }

    for (i = 0; i < length; ++i) {
        const int *p = x + (long)i * stride;
        int v = *p;
        int mag = (v >= 0) ? v : -v;
        int b = (mag + i) % bucket_count;

        if (v >= cutoff) {
            bucket_sum[b] += (long)v;
            bucket_cnt[b] += 1;
        } else if ((i & 1) == 0) {
            bucket_sum[b] -= (long)v;
        }
    }

    for (i = 0; i < bucket_count; ++i) {
        if (bucket_cnt[i] > 0) {
            score += bucket_sum[i] / bucket_cnt[i];
        } else if ((i & 3) == 0) {
            score += bucket_sum[i];
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long bucketed_stride_reduce(const int *x,
                           int length,
                           int stride,
                           int bucket_count,
                           int cutoff,
                           long *bucket_sum,
                           int *bucket_cnt)
{
    if (!x || !bucket_sum || !bucket_cnt || length <= 0 || stride <= 0 || bucket_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bucket_count; ++i) {
        bucket_sum[i] = 0;
        bucket_cnt[i] = 0;
    }

    const int *p = x;
    for (int i = 0; i < length; ++i) {
        int v = *p;
        int mag = (v >= 0) ? v : -v;
        int b = (mag + i) % bucket_count;

        if (v >= cutoff) {
            bucket_sum[b] += (long)v;
            bucket_cnt[b] += 1;
        } else if ((i & 1) == 0) {
            bucket_sum[b] -= (long)v;
        }

        p += stride;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)bucket_count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < bucket_count;) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(bucket_count - i));

        vint64m2_t vsum = __riscv_vle64_v_i64m2((const int64_t *)(bucket_sum + i), vl);
        vint32m1_t vcnt32 = __riscv_vle32_v_i32m1(bucket_cnt + i, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vcnt32, 0, vl);
        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vcnt32, 0, vl);

        vint64m2_t vcnt64 = __riscv_vwcvt_x_x_v_i64m2(vcnt32, vl);
        vint64m2_t vone64 = __riscv_vmv_v_x_i64m2(1, vl);
        vint64m2_t vcnt_nz = __riscv_vmerge_vvm_i64m2(vcnt64, vone64, mzero, vl);
        vint64m2_t vdiv = __riscv_vdiv_vv_i64m2(vsum, vcnt_nz, vl);

        vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
        vuint64m2_t vidx = __riscv_vadd_vx_u64m2(vid, (uint64_t)i, vl);
        vuint64m2_t vmod = __riscv_vand_vx_u64m2(vidx, 3u, vl);
        vbool32_t mmod0 = __riscv_vmseq_vx_u64m2_b32(vmod, 0u, vl);
        vbool32_t msum = __riscv_vmand_mm_b32(mzero, mmod0, vl);

        vint64m2_t vcontrib = __riscv_vmv_v_x_i64m2(0, vl);
        vcontrib = __riscv_vadd_vv_i64m2_m(mpos, vcontrib, vdiv, vl);
        vcontrib = __riscv_vadd_vv_i64m2_m(msum, vcontrib, vsum, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);
        i += (int)vl;
    }

    int64_t acc_buf[vlmax];
    __riscv_vse64_v_i64m2(acc_buf, vacc, vlmax);
    long score = 0;
    for (size_t j = 0; j < vlmax; ++j) {
        score += (long)acc_buf[j];
    }

    return score;
}
