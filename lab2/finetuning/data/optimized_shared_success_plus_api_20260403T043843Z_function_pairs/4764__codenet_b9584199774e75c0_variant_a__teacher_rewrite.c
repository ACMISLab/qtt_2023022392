/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4764
 * Dataset record id: teacher::codenet_b9584199774e75c0_variant_a::grounded_direct_v1
 * sample_id: codenet_b9584199774e75c0_variant_a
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
int summarize_strided_runs(const int *src, int n, int stride, int *values, int *lengths, long long *totals, int capacity)
{
    if (!src || !values || !lengths || !totals || n <= 0 || stride <= 0 || capacity <= 0) {
        return 0;
    }

    int i = 0;
    int out = 0;
    int current = src[0];
    int len = 0;
    long long total = 0;

    while (i < n) {
        int v = src[i * stride];

        if (v == current) {
            len++;
            total += v;
        } else {
            if (out >= capacity) {
                return out;
            }
            values[out] = current;
            lengths[out] = len;
            totals[out] = total;
            out++;

            current = v;
            len = 1;
            total = v;
        }

        if (v > 0 && i + 1 < n) {
            int next = src[(i + 1) * stride];
            if (next < v) {
                total += (long long)(v - next);
            }
        }

        i++;
    }

    if (out < capacity) {
        values[out] = current;
        lengths[out] = len;
        totals[out] = total;
        out++;
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_runs(const int *src, int n, int stride, int *values, int *lengths, long long *totals, int capacity)
{
    if (!src || !values || !lengths || !totals || n <= 0 || stride <= 0 || capacity <= 0) {
        return 0;
    }

    int out = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        int current = src[(ptrdiff_t)i * stride];
        int run_end = i;

        while (run_end < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - run_end));
            const int32_t *base = (const int32_t *)(src + (ptrdiff_t)run_end * stride);
            vint32m1_t v = (stride == 1) ? __riscv_vle32_v_i32m1(base, vl)
                                         : __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(v, current, vl);
            long first = __riscv_vfirst_m_b32(mismatch, vl);
            if (first < 0) {
                run_end += (int)vl;
            } else {
                run_end += (int)first;
                break;
            }
        }

        int len = run_end - i;
        long long total = (long long)current * (long long)len;
        if (current > 0 && run_end < n) {
            int next = src[(ptrdiff_t)run_end * stride];
            if (next < current) {
                total += (long long)(current - next);
            }
        }

        if (out >= capacity) {
            return out;
        }
        values[out] = current;
        lengths[out] = len;
        totals[out] = total;
        out++;

        i = run_end;
    }

    return out;
}
