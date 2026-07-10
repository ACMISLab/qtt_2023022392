/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4406
 * Dataset record id: teacher::codenet_aa3a0dbb2dfe1a45_variant_a::grounded_direct_v1
 * sample_id: codenet_aa3a0dbb2dfe1a45_variant_a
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
int build_stride_penalty_map(const int *input, int length, int stride, int radius, int trigger, int *penalty, long long *sum_out)
{
    if (!input || !penalty || length <= 0 || stride <= 0 || radius < 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        penalty[i] = 0;
    }

    long long total = 0;
    int updates = 0;

    for (int i = 0; i < length; i += stride) {
        int center = input[i];
        total += center;

        if (center >= trigger) {
            int left = i - radius;
            int right = i + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= length) {
                right = length - 1;
            }

            for (int j = left; j <= right; ++j) {
                int diff = center - input[j];
                if (diff > penalty[j]) {
                    penalty[j] = diff;
                    ++updates;
                }
            }
        } else {
            int next = i + stride;
            if (next < length && input[next] > center) {
                total += input[next] - center;
            }
        }
    }

    for (int i = 1; i < length; ++i) {
        if (penalty[i] > 0 && input[i] < input[i - 1]) {
            total += (long long)(input[i - 1] - input[i]);
        }
    }

    if (sum_out) {
        *sum_out = total;
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_penalty_map(const int *input, int length, int stride, int radius, int trigger, int *penalty, long long *sum_out)
{
    if (!input || !penalty || length <= 0 || stride <= 0 || radius < 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(penalty + i, vz, vl);
        i += (int)vl;
    }

    long long total = 0;
    int updates = 0;

    for (int i = 0; i < length; i += stride) {
        int center = input[i];
        total += center;

        if (center >= trigger) {
            int left = i - radius;
            int right = i + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= length) {
                right = length - 1;
            }

            for (int j = left; j <= right; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(right - j + 1));
                vint32m1_t vin = __riscv_vle32_v_i32m1(input + j, vl);
                vint32m1_t vpen = __riscv_vle32_v_i32m1(penalty + j, vl);
                vint32m1_t vcenter = __riscv_vmv_v_x_i32m1(center, vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcenter, vin, vl);
                vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vdiff, vpen, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vpen, vdiff, m, vl);
                __riscv_vse32_v_i32m1(penalty + j, vout, vl);
                updates += (int)__riscv_vcpop_m_b32(m, vl);
                j += (int)vl;
            }
        } else {
            int next = i + stride;
            if (next < length && input[next] > center) {
                total += input[next] - center;
            }
        }
    }

    for (int i = 1; i < length; ++i) {
        if (penalty[i] > 0 && input[i] < input[i - 1]) {
            total += (long long)(input[i - 1] - input[i]);
        }
    }

    if (sum_out) {
        *sum_out = total;
    }
    return updates;
}
