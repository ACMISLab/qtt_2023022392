/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3523
 * Dataset record id: teacher::codenet_86c5441ba58ca803_variant_a::grounded_direct_v1
 * sample_id: codenet_86c5441ba58ca803_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void stride_topk_prefix_sum(const int *src, int n, int stride, int k, int *top_vals, int *top_idx, long long *prefix_sum) {
    if (k <= 0 || stride <= 0) {
        return;
    }

    int used = 0;
    int out_pos = 0;
    long long running_sum = 0;

    for (int i = 0; i < n; i += stride) {
        int v = src[i];
        running_sum += (long long)v;
        prefix_sum[out_pos++] = running_sum;

        int insert_pos = used;
        if (used < k) {
            used++;
        } else if (v <= top_vals[k - 1]) {
            continue;
        } else {
            insert_pos = k - 1;
        }

        while (insert_pos > 0 && top_vals[insert_pos - 1] < v) {
            if (insert_pos < k) {
                top_vals[insert_pos] = top_vals[insert_pos - 1];
                top_idx[insert_pos] = top_idx[insert_pos - 1];
            }
            insert_pos--;
        }

        if (insert_pos < k) {
            top_vals[insert_pos] = v;
            top_idx[insert_pos] = i;
        }
    }

    for (int i = used; i < k; ++i) {
        top_vals[i] = 0;
        top_idx[i] = -1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void stride_topk_prefix_sum(const int *src, int n, int stride, int k, int *top_vals, int *top_idx, long long *prefix_sum)
{
    if (k <= 0 || stride <= 0) {
        return;
    }

    int used = 0;
    long long running_sum = 0;

    int sample_count = 0;
    if (n > 0) {
        sample_count = (n - 1) / stride + 1;
    }

    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int p = 0;
    while (p < sample_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - p));

        const int32_t *base = (const int32_t *)(src + p * stride);
        vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);

        vint64m2_t prefix = v64;
        vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint64m2_t shifted = __riscv_vslideup_vx_i64m2(vzero, prefix, offset, vl);
            prefix = __riscv_vadd_vv_i64m2(prefix, shifted, vl);
        }

        prefix = __riscv_vadd_vx_i64m2(prefix, (int64_t)running_sum, vl);
        __riscv_vse64_v_i64m2((int64_t *)(prefix_sum + p), prefix, vl);

        vint64m2_t last = __riscv_vslidedown_vx_i64m2(prefix, vl - 1, vl);
        running_sum = (long long)__riscv_vmv_x_s_i64m2_i64(last);

        for (size_t t = 0; t < vl; ++t) {
            int idx = (p + (int)t) * stride;
            int v = src[idx];

            int insert_pos = used;
            if (used < k) {
                used++;
            } else if (v <= top_vals[k - 1]) {
                continue;
            } else {
                insert_pos = k - 1;
            }

            while (insert_pos > 0 && top_vals[insert_pos - 1] < v) {
                if (insert_pos < k) {
                    top_vals[insert_pos] = top_vals[insert_pos - 1];
                    top_idx[insert_pos] = top_idx[insert_pos - 1];
                }
                insert_pos--;
            }

            if (insert_pos < k) {
                top_vals[insert_pos] = v;
                top_idx[insert_pos] = idx;
            }
        }
        p += (int)vl;
    }

    for (int i = used; i < k; ++i) {
        top_vals[i] = 0;
        top_idx[i] = -1;
    }
}
