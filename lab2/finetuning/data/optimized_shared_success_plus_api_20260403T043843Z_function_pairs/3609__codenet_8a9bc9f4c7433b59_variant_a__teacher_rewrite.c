/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3609
 * Dataset record id: teacher::codenet_8a9bc9f4c7433b59_variant_a::grounded_direct_v1
 * sample_id: codenet_8a9bc9f4c7433b59_variant_a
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
long long apply_conditional_stride_updates(int *arr, int n, const int *indices, const int *deltas, int op_count, int stride, int threshold, long long *history) {
    long long tracked_sum = 0;

    if (arr == 0 || indices == 0 || deltas == 0 || history == 0 || n <= 0 || op_count <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if ((v & 1) == 0 && v >= threshold) {
            tracked_sum += v;
        }
    }

    for (int t = 0; t < op_count; ++t) {
        long long raw_idx = (long long)indices[t];
        if (raw_idx < 0) {
            raw_idx = -raw_idx;
        }
        int idx = (int)(raw_idx % n);

        int old_v = arr[idx];
        int tracked_pos = (idx % stride == 0);

        if (tracked_pos && (old_v & 1) == 0 && old_v >= threshold) {
            tracked_sum -= old_v;
        }

        int step = deltas[t];
        if (old_v < threshold) {
            arr[idx] = old_v + step * 2;
        } else if (((t + idx) & 1) == 0) {
            arr[idx] = old_v + step;
        } else {
            arr[idx] = old_v - step;
        }

        int new_v = arr[idx];
        if (tracked_pos && (new_v & 1) == 0 && new_v >= threshold) {
            tracked_sum += new_v;
        }

        history[t] = tracked_sum;
    }

    return tracked_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long apply_conditional_stride_updates(int *arr, int n, const int *indices, const int *deltas, int op_count, int stride, int threshold, long long *history)
{
    long long tracked_sum = 0;

    if (arr == 0 || indices == 0 || deltas == 0 || history == 0 || n <= 0 || op_count <= 0 || stride <= 0) {
        return 0;
    }

    {
        int sample_count = (n - 1) / stride + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e32mf2((size_t)-1);
        const int vlmax_i = (int)vlmax;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

        int k = 0;
        for (; k + vlmax_i <= sample_count; k += vlmax_i) {
            const size_t vl = vlmax;
            vint32mf2_t v = __riscv_vlse32_v_i32mf2(arr + (ptrdiff_t)k * stride, byte_stride, vl);

            vint32mf2_t vlsb = __riscv_vand_vx_i32mf2(v, 1, vl);
            vbool64_t meven = __riscv_vmseq_vx_i32mf2_b64(vlsb, 0, vl);
            vbool64_t mge = __riscv_vmsge_vx_i32mf2_b64(v, threshold, vl);
            vbool64_t m = __riscv_vmand_mm_b64(meven, mge, vl);

            vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vl);
            vint32mf2_t vfilt = __riscv_vmerge_vvm_i32mf2(vzero32, v, m, vl);
            vint64m1_t v64 = __riscv_vsext_vf2_i64m1(vfilt, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, v64, vl);
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero64, vlmax);
        int64_t vec_sum = 0;
        __riscv_vse64_v_i64m1(&vec_sum, vred, 1);
        tracked_sum += (long long)vec_sum;

        for (; k < sample_count; ++k) {
            int x = arr[k * stride];
            if ((x & 1) == 0 && x >= threshold) {
                tracked_sum += (long long)x;
            }
        }
    }

    for (int t = 0; t < op_count; ++t) {
        long long raw_idx = (long long)indices[t];
        if (raw_idx < 0) {
            raw_idx = -raw_idx;
        }
        int idx = (int)(raw_idx % n);

        int old_v = arr[idx];
        int tracked_pos = (idx % stride == 0);

        if (tracked_pos && (old_v & 1) == 0 && old_v >= threshold) {
            tracked_sum -= (long long)old_v;
        }

        int step = deltas[t];
        if (old_v < threshold) {
            arr[idx] = old_v + step * 2;
        } else if (((t + idx) & 1) == 0) {
            arr[idx] = old_v + step;
        } else {
            arr[idx] = old_v - step;
        }

        int new_v = arr[idx];
        if (tracked_pos && (new_v & 1) == 0 && new_v >= threshold) {
            tracked_sum += (long long)new_v;
        }

        history[t] = tracked_sum;
    }

    return tracked_sum;
}
