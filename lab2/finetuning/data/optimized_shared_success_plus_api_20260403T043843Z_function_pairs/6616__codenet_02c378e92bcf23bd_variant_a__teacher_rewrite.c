/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6616
 * Dataset record id: teacher::codenet_02c378e92bcf23bd_variant_a::grounded_direct_v1
 * sample_id: codenet_02c378e92bcf23bd_variant_a
 * split: val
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
int reduce_runs_with_stride(const int *x, int length, int stride, int threshold, int *run_metric) {
    if (x == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int run_id = 0;
    int total = 0;

    while (i < length) {
        int v = x[i * stride];
        int count = 1;
        int run_sum = v;

        while (i + count < length && x[(i + count) * stride] == v) {
            run_sum += v;
            count++;
        }

        if (count >= threshold) {
            total += run_sum;
            if (run_metric) {
                run_metric[run_id] = run_sum;
            }
        } else {
            total -= count * v;
            if (run_metric) {
                run_metric[run_id] = -count;
            }
        }

        run_id++;
        i += count;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_runs_with_stride(const int *x, int length, int stride, int threshold, int *run_metric)
{
    if (x == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int i = 0;
    int run_id = 0;
    int total = 0;

    while (i < length) {
        int v = x[(ptrdiff_t)i * (ptrdiff_t)stride];
        int count = 1;
        int run_sum = v;
        int j = i + 1;

        while (j < length) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(length - j));
            const int32_t *base = (const int32_t *)(x + (ptrdiff_t)j * (ptrdiff_t)stride);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(vs, v, vl);
            long first = __riscv_vfirst_m_b32(mismatch, vl);
            int advanced = (first < 0) ? (int)vl : (int)first;

            run_sum += advanced * v;
            count += advanced;
            j += advanced;

            if (first >= 0) {
                break;
            }
        }

        if (count >= threshold) {
            total += run_sum;
            if (run_metric) {
                run_metric[run_id] = run_sum;
            }
        } else {
            total -= count * v;
            if (run_metric) {
                run_metric[run_id] = -count;
            }
        }

        run_id += 1;
        i += count;
    }

    return total;
}
