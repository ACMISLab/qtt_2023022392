/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2412
 * Dataset record id: teacher::codenet_578411f453f6f622_variant_a::grounded_direct_v1
 * sample_id: codenet_578411f453f6f622_variant_a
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
int backward_stride_bucket_reduce(const int *src, int n, int stride, int cutoff, int *bucket, int bucket_len) {
    if (!src || !bucket || n <= 0 || bucket_len <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int t = 0; t < bucket_len; ++t) {
        bucket[t] = 0;
    }

    int accepted = 0;
    long long weighted_sum = 0;

    for (int i = 0; i < n; ++i) {
        int base = (n - 1) - i;
        for (int gap = 0; gap < 6; ++gap) {
            int anchor = base - gap * stride;
            for (int hop = 0; hop < 8; ++hop) {
                int idx = anchor - hop;
                if ((unsigned)idx < (unsigned)n) {
                    int v = *(src + idx);
                    int b = (gap * 8 + hop) % bucket_len;

                    if (v > cutoff) {
                        bucket[b] += v;
                        accepted++;
                    } else {
                        bucket[b] -= (v >> 1);
                    }

                    weighted_sum += (long long)v * (hop + 1);
                }
            }
        }
    }

    bucket[0] += (int)(weighted_sum % 1000003LL);
    return accepted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int backward_stride_bucket_reduce(const int *src, int n, int stride, int cutoff, int *bucket, int bucket_len)
{
    if (!src || !bucket || n <= 0 || bucket_len <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int t = 0; t < bucket_len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_len - t));
        __riscv_vse32_v_i32m1(bucket + t, __riscv_vmv_v_x_i32m1(0, vl), vl);
        t += (int)vl;
    }

    size_t vlmax8 = __riscv_vsetvl_e32m1(8);
    vint32m1_t vaccepted = __riscv_vmv_v_x_i32m1(0, vlmax8);
    vint64m2_t vwsum = __riscv_vmv_v_x_i64m2(0, vlmax8);

    int accepted_scalar = 0;
    long long weighted_sum_scalar = 0;
    const ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ++i) {
        int base = (n - 1) - i;
        for (int gap = 0; gap < 6; ++gap) {
            int anchor = base - gap * stride;
            if (anchor < 0) {
                continue;
            }

            int count = anchor + 1;
            if (count > 8) {
                count = 8;
            }

            int hop_base = gap * 8;
            int hop = 0;
            size_t remaining = (size_t)count;

            if (bucket_len < 8) {
                for (; hop < (int)remaining; ++hop) {
                    int idx = anchor - hop;
                    int v = src[idx];
                    int b = (hop_base + hop) % bucket_len;

                    if (v > cutoff) {
                        bucket[b] += v;
                        accepted_scalar++;
                    } else {
                        bucket[b] -= (v >> 1);
                    }

                    weighted_sum_scalar += (long long)v * (long long)(hop + 1);
                }
                continue;
            }

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                const int *p = src + (anchor - hop);
                vint32m1_t vval = __riscv_vlse32_v_i32m1(p, neg_byte_stride, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vhop_idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)hop, vl);
                vuint32m1_t vweight_u = __riscv_vadd_vx_u32m1(vhop_idx, 1u, vl);
                vint32m1_t vweight = __riscv_vreinterpret_v_u32m1_i32m1(vweight_u);
                vwsum = __riscv_vadd_vv_i64m2(vwsum, __riscv_vwmul_vv_i64m2(vval, vweight, vl), vl);

                vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vval, cutoff, vl);
                vint32m1_t vgt01 =
                    __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), __riscv_vmv_v_x_i32m1(1, vl), mask_gt, vl);
                vaccepted = __riscv_vadd_vv_i32m1(vaccepted, vgt01, vl);

                int base_mod = (hop_base + hop) % bucket_len;
                vuint32m1_t vb = __riscv_vadd_vx_u32m1(vid, (uint32_t)base_mod, vl);
                vbool32_t mask_ge = __riscv_vmsgeu_vx_u32m1_b32(vb, (uint32_t)bucket_len, vl);
                vb = __riscv_vsub_vx_u32m1_m(mask_ge, vb, (uint32_t)bucket_len, vl);
                vuint32m1_t vbyte_off = __riscv_vsll_vx_u32m1(vb, 2, vl);

                vint32m1_t vcur = __riscv_vluxei32_v_i32m1(bucket, vbyte_off, vl);
                vint32m1_t vsh = __riscv_vsra_vx_i32m1(vval, 1, vl);
                vint32m1_t vnegsh = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vsh, vl);
                vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vnegsh, vval, mask_gt, vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vdelta, vl);
                __riscv_vsuxei32_v_i32m1(bucket, vbyte_off, vcur, vl);

                hop += (int)vl;
                remaining -= vl;
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax8);
    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax8);
    vint32m1_t vaccepted_sum = __riscv_vredsum_vs_i32m1_i32m1(vaccepted, vacc0, vlmax8);
    int accepted_buf[1];
    __riscv_vse32_v_i32m1(accepted_buf, vaccepted_sum, 1);
    int accepted = accepted_scalar + accepted_buf[0];

    __riscv_vsetvl_e64m2(vlmax8);
    vint64m1_t wacc0 = __riscv_vmv_v_x_i64m1(0, vlmax8);
    vint64m1_t wsum_vec = __riscv_vredsum_vs_i64m2_i64m1(vwsum, wacc0, vlmax8);
    int64_t wsum_buf[1];
    __riscv_vse64_v_i64m1(wsum_buf, wsum_vec, 1);
    long long weighted_sum = weighted_sum_scalar + (long long)wsum_buf[0];

    bucket[0] += (int)(weighted_sum % 1000003LL);
    return accepted;
}
