/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0335
 * Dataset record id: teacher::codenet_038ae4a67652f93a_variant_a::grounded_direct_v1
 * sample_id: codenet_038ae4a67652f93a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int strided_peak_propagation_reduce(const int *input, int n, int stride, int threshold, int *marks, long long *reduced_sum)
{
    if (input == 0 || marks == 0 || reduced_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        marks[i] = 0;
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        int v = *(input + i);
        if (v > threshold) {
            int gain = v - threshold;
            for (int j = i + stride; j < n; j += stride) {
                marks[j] += gain;
            }
            acc += v;
        } else {
            if ((i % stride) == 0 && marks[i] > 0) {
                marks[i] -= 1;
            }
            acc -= v;
        }
    }

    for (int i = 0; i < n; ++i) {
        if (marks[i] > threshold) {
            acc += marks[i];
        }
    }

    *reduced_sum = acc;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_peak_propagation_reduce(const int *input, int n, int stride, int threshold, int *marks, long long *reduced_sum)
{
    if (input == 0 || marks == 0 || reduced_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(marks + i), vzero, vl);
        i += (int)vl;
    }

    long long acc = 0;
    int mod = 0;
    for (int i = 0; i < n; ++i) {
        int v = input[i];
        if (v > threshold) {
            int gain = v - threshold;
            int start = i + stride;
            if (start < n) {
                if (stride == 1) {
                    for (int j = start; j < n;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                        vint32m1_t vmarks = __riscv_vle32_v_i32m1((const int32_t *)(marks + j), vl);
                        vmarks = __riscv_vadd_vx_i32m1(vmarks, gain, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(marks + j), vmarks, vl);
                        j += (int)vl;
                    }
                } else {
                    int count = (n - start + stride - 1) / stride;
                    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
                    int k = 0;
                    while (k < count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                        int *base = marks + start + k * stride;
                        vint32m1_t vmarks =
                            __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
                        vmarks = __riscv_vadd_vx_i32m1(vmarks, gain, vl);
                        __riscv_vsse32_v_i32m1((int32_t *)base, byte_stride, vmarks, vl);
                        k += (int)vl;
                    }
                }
            }
            acc += (long long)v;
        } else {
            if (mod == 0) {
                int m = marks[i];
                if (m > 0) {
                    marks[i] = m - 1;
                }
            }
            acc -= (long long)v;
        }

        mod += 1;
        if (mod == stride) {
            mod = 0;
        }
    }

    vint64m1_t vzero64_init = __riscv_vmv_v_x_i64m1(0, 1);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vmarks = __riscv_vle32_v_i32m1((const int32_t *)(marks + i), vl);
        vbool32_t mask = __riscv_vmsgt_vx_i32m1_b32(vmarks, threshold, vl);
        vint32m1_t vsel = __riscv_vmerge_vxm_i32m1(vmarks, 0, mask, vl);
        vint64m1_t vred = __riscv_vwredsum_vs_i32m1_i64m1(vsel, vzero64_init, vl);
        int64_t partial;
        __riscv_vse64_v_i64m1(&partial, vred, 1);
        acc += (long long)partial;
        i += (int)vl;
    }

    *reduced_sum = acc;
    return 0;
}
