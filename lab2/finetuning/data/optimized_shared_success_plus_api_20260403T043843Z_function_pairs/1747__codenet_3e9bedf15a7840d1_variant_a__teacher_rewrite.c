/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1747
 * Dataset record id: teacher::codenet_3e9bedf15a7840d1_variant_a::grounded_direct_v1
 * sample_id: codenet_3e9bedf15a7840d1_variant_a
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
int collect_negative_strided_mins(const int *data, int n, int stride, int block_len, int *picked_idx, int max_picks, long long *picked_sum)
{
    if (!data || !picked_idx || !picked_sum || n < 0 || stride <= 0 || block_len <= 0 || max_picks < 0) {
        return -1;
    }

    int out = 0;
    long long sum = 0;
    int base = 0;

    for (; base < n && out < max_picks; ) {
        int min_idx = -1;
        int next_base = base;

        for (int t = 0; t < block_len && next_base < n; ++t, next_base += stride) {
            int cur = *(data + next_base);
            if (min_idx < 0) {
                min_idx = next_base;
            } else {
                int best = *(data + min_idx);
                if (cur < best || (cur == best && next_base < min_idx)) {
                    min_idx = next_base;
                }
            }
        }

        if (min_idx >= 0 && *(data + min_idx) < 0) {
            picked_idx[out++] = min_idx;
            sum += *(data + min_idx);
        }

        if (next_base == base) {
            break;
        }
        base = next_base;
    }

    *picked_sum = sum;
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_negative_strided_mins(const int *data, int n, int stride, int block_len, int *picked_idx, int max_picks, long long *picked_sum)
{
    if (!data || !picked_idx || !picked_sum || n < 0 || stride <= 0 || block_len <= 0 || max_picks < 0) {
        return -1;
    }

    int out = 0;
    long long sum = 0;
    int base = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (base < n && out < max_picks) {
        int available = ((n - 1 - base) / stride) + 1;
        int steps = block_len < available ? block_len : available;
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)steps);
        vint64m2_t vbest = __riscv_vmv_v_x_i64m2(INT64_MAX, vlmax);

        int t = 0;
        while (t < steps) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(steps - t));

            const int *chunk_base = data + base + t * stride;
            vint32m1_t vcur32 = __riscv_vlse32_v_i32m1(chunk_base, byte_stride, vl);
            vint64m2_t vcur64 = __riscv_vsext_vf2_i64m2(vcur32, vl);
            vint64m2_t vhi = __riscv_vsll_vx_i64m2(vcur64, 32, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
            vid = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);
            vint32m1_t vid_s = __riscv_vreinterpret_v_u32m1_i32m1(vid);
            vint64m2_t vid64 = __riscv_vsext_vf2_i64m2(vid_s, vl);

            vint64m2_t vkey = __riscv_vor_vv_i64m2(vhi, vid64, vl);
            vbest = __riscv_vmin_vv_i64m2(vbest, vkey, vl);
            t += (int)vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(INT64_MAX, (size_t)1);
        vint64m1_t vred = __riscv_vredmin_vs_i64m2_i64m1(vbest, vinit, vlmax);
        int64_t best_key = 0;
        __riscv_vse64_v_i64m1(&best_key, vred, (size_t)1);

        int min_val = (int)(best_key >> 32);
        int min_idx = (int)(uint32_t)best_key;

        if (min_val < 0) {
            picked_idx[out++] = min_idx;
            sum += (long long)min_val;
        }

        int next_base = base + steps * stride;
        if (next_base == base) {
            break;
        }
        base = next_base;
    }

    *picked_sum = sum;
    return out;
}
