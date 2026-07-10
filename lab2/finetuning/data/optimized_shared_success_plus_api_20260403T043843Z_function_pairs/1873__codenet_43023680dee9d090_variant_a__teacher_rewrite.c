/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1873
 * Dataset record id: teacher::codenet_43023680dee9d090_variant_a::grounded_direct_v1
 * sample_id: codenet_43023680dee9d090_variant_a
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
int compact_strided_runs(const int *src, int n, int stride, int min_run, int *dst, int *counts, long long *reduction)
{
    if (src == 0 || dst == 0 || counts == 0 || n <= 0 || stride <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    int i = 0;
    int out = 0;
    long long acc = 0;

    while (i < n) {
        int current = src[i * stride];
        int run = 1;
        int j = i + 1;

        while (j < n && src[j * stride] == current) {
            run++;
            j++;
        }

        if (run >= min_run || (current & 1) == 0) {
            dst[out] = current;
            counts[out] = run;
            acc += (long long)current * (long long)run;
            out++;
        } else {
            acc -= current;
        }

        i = j;
    }

    if (reduction) {
        *reduction = acc;
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_strided_runs(const int *src, int n, int stride, int min_run,
                         int *dst, int *counts, long long *reduction)
{
    if (src == 0 || dst == 0 || counts == 0 || n <= 0 || stride <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    int i = 0;
    int out = 0;
    long long acc = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    while (i < n) {
        int current = src[(ptrdiff_t)i * stride];
        int run = 1;
        int j = i + 1;

        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t v;
            if (stride == 1) {
                v = __riscv_vle32_v_i32m1(src + j, vl);
            } else {
                v = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)j * stride,
                                           byte_stride, vl);
            }

            vbool32_t neq = __riscv_vmsne_vx_i32m1_b32(v, current, vl);
            long pos = __riscv_vfirst_m_b32(neq, vl);
            if (pos < 0) {
                run += (int)vl;
                j += (int)vl;
                continue;
            }
            run += (int)pos;
            j += (int)pos;
            break;
        }

        if (run >= min_run || (current & 1) == 0) {
            dst[out] = current;
            counts[out] = run;
            acc += (long long)current * (long long)run;
            out++;
        } else {
            acc -= current;
        }

        i = j;
    }

    if (reduction) {
        *reduction = acc;
    }

    return out;
}
