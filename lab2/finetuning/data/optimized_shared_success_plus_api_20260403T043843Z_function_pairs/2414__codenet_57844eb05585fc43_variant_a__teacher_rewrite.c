/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2414
 * Dataset record id: teacher::codenet_57844eb05585fc43_variant_a::grounded_direct_v1
 * sample_id: codenet_57844eb05585fc43_variant_a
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
int partition_stride_reduce(int *x, int n, int stride, int pivot_index, long long *less_sum, long long *greater_score)
{
    int a, b, c, d, i;

    if (x == 0 || less_sum == 0 || greater_score == 0) {
        return -1;
    }
    if (n <= 0 || stride <= 0 || pivot_index < 0 || pivot_index >= n) {
        return -1;
    }

    {
        int v = x[pivot_index * stride];
        a = 0;
        b = 0;
        c = n - 1;
        d = n - 1;

        while (1) {
            while (b <= c) {
                int bi = b * stride;
                int cur = x[bi];
                if (cur > v) {
                    break;
                }
                if (cur == v) {
                    int ai = a * stride;
                    int t = x[ai];
                    x[ai] = x[bi];
                    x[bi] = t;
                    a++;
                }
                b++;
            }

            while (b <= c) {
                int ci = c * stride;
                int cur = x[ci];
                if (cur < v) {
                    break;
                }
                if (cur == v) {
                    int di = d * stride;
                    int t = x[ci];
                    x[ci] = x[di];
                    x[di] = t;
                    d--;
                }
                c--;
            }

            if (b > c) {
                break;
            }

            {
                int bi = b * stride;
                int ci = c * stride;
                int t = x[bi];
                x[bi] = x[ci];
                x[ci] = t;
            }
            b++;
            c--;
        }

        {
            int left_block = a < (b - a) ? a : (b - a);
            for (i = 0; i < left_block; i++) {
                int li = i * stride;
                int ri = (b - left_block + i) * stride;
                int t = x[li];
                x[li] = x[ri];
                x[ri] = t;
            }
        }

        {
            int right_block_count = d - c;
            int right_tail = n - d - 1;
            int right_block = right_block_count < right_tail ? right_block_count : right_tail;
            for (i = 0; i < right_block; i++) {
                int li = (b + i) * stride;
                int ri = (n - right_block + i) * stride;
                int t = x[li];
                x[li] = x[ri];
                x[ri] = t;
            }
        }

        *less_sum = 0;
        *greater_score = 0;
        for (i = 0; i < n; i++) {
            int idx = i * stride;
            int val = x[idx];
            if (val < v) {
                *less_sum += (long long)val;
            } else if (val > v) {
                if ((i & 1) == 0) {
                    *greater_score += (long long)val;
                } else {
                    *greater_score += (long long)(val - v);
                }
            }
        }
    }

    return b - a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_reduce(int *x, int n, int stride, int pivot_index, long long *less_sum, long long *greater_score)
{
    int a, b, c, d, i;

    if (x == 0 || less_sum == 0 || greater_score == 0) {
        return -1;
    }
    if (n <= 0 || stride <= 0 || pivot_index < 0 || pivot_index >= n) {
        return -1;
    }

    {
        int v = x[pivot_index * stride];
        a = 0;
        b = 0;
        c = n - 1;
        d = n - 1;

        while (1) {
            while (b <= c) {
                int bi = b * stride;
                int cur = x[bi];
                if (cur > v) {
                    break;
                }
                if (cur == v) {
                    int ai = a * stride;
                    int t = x[ai];
                    x[ai] = x[bi];
                    x[bi] = t;
                    a++;
                }
                b++;
            }

            while (b <= c) {
                int ci = c * stride;
                int cur = x[ci];
                if (cur < v) {
                    break;
                }
                if (cur == v) {
                    int di = d * stride;
                    int t = x[ci];
                    x[ci] = x[di];
                    x[di] = t;
                    d--;
                }
                c--;
            }

            if (b > c) {
                break;
            }

            {
                int bi = b * stride;
                int ci = c * stride;
                int t = x[bi];
                x[bi] = x[ci];
                x[ci] = t;
            }
            b++;
            c--;
        }

        {
            int left_block = a < (b - a) ? a : (b - a);
            for (i = 0; i < left_block; i++) {
                int li = i * stride;
                int ri = (b - left_block + i) * stride;
                int t = x[li];
                x[li] = x[ri];
                x[ri] = t;
            }
        }

        {
            int right_block_count = d - c;
            int right_tail = n - d - 1;
            int right_block = right_block_count < right_tail ? right_block_count : right_tail;
            for (i = 0; i < right_block; i++) {
                int li = (b + i) * stride;
                int ri = (n - right_block + i) * stride;
                int t = x[li];
                x[li] = x[ri];
                x[ri] = t;
            }
        }

        *less_sum = 0;
        *greater_score = 0;

        {
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
            vint64m2_t vless = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint64m2_t vgt = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (i = 0; i < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                const int32_t *base = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride);
                vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                vbool32_t mask_less = __riscv_vmslt_vx_i32m1_b32(vv, v, vl);
                vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vv, v, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

                vint32m1_t vless_i32 = __riscv_vmerge_vvm_i32m1(vzero, vv, mask_less, vl);
                vless = __riscv_vadd_vv_i64m2(vless, __riscv_vwmul_vv_i64m2(vless_i32, vone, vl), vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vl);
                vbool32_t mask_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
                vbool32_t mask_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);
                vbool32_t mask_gt_even = __riscv_vmand_mm_b32(mask_gt, mask_even, vl);
                vbool32_t mask_gt_odd = __riscv_vmand_mm_b32(mask_gt, mask_odd, vl);

                vint32m1_t vgt_i32 = vzero;
                vgt_i32 = __riscv_vmerge_vvm_i32m1(vgt_i32, vv, mask_gt_even, vl);
                vint32m1_t vv_minus_v = __riscv_vsub_vx_i32m1(vv, v, vl);
                vgt_i32 = __riscv_vmerge_vvm_i32m1(vgt_i32, vv_minus_v, mask_gt_odd, vl);
                vgt = __riscv_vadd_vv_i64m2(vgt, __riscv_vwmul_vv_i64m2(vgt_i32, vone, vl), vl);

                i += (int)vl;
            }

            __riscv_vsetvl_e64m2(vlmax);
            vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vless_sum = __riscv_vredsum_vs_i64m2_i64m1(vless, vacc0, vlmax);
            vint64m1_t vgt_sum = __riscv_vredsum_vs_i64m2_i64m1(vgt, vacc0, vlmax);

            int64_t sum_buf[1];
            __riscv_vse64_v_i64m1(sum_buf, vless_sum, 1);
            *less_sum = (long long)sum_buf[0];
            __riscv_vse64_v_i64m1(sum_buf, vgt_sum, 1);
            *greater_score = (long long)sum_buf[0];
        }
    }

    return b - a;
}
