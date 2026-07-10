/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7185
 * Dataset record id: teacher::codenet_8c4775707c7496e2_variant_a::whitelist_strict_v1
 * sample_id: codenet_8c4775707c7496e2_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
double stride_blend_reduce(const double *input, double *state, int count, int stride, int period, double gain)
{
    int i;
    double sum = 0.0;
    double max_value = 0.0;

    if (!input || !state || count <= 0 || stride <= 0 || period <= 1) {
        return 0.0;
    }

    for (i = 0; i < count; ++i) {
        int idx = i * stride;
        double a = (double)((3 * (i + 1) + 1) % period) / (double)period;
        double b = (double)((7 * i + 3) % period) / (double)period;
        double value = (*(input + idx)) * (gain + a) - b;

        if (i > 0) {
            value += 0.2 * (*(state + idx - stride));
        }

        if (value < 0.0) {
            value *= 0.35;
        } else if (value > 1.0) {
            value = 1.0 + (value - 1.0) * 0.1;
        }

        *(state + idx) = value;
        sum += value;
        if (value > max_value) {
            max_value = value;
        }
    }

    for (i = 0; i < count; ++i) {
        int idx = i * stride;
        double value = *(state + idx);
        if (value < max_value * 0.25) {
            *(state + idx) = value + (max_value - value) * 0.05;
        }
    }

    return sum / (double)count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double stride_blend_reduce(const double *input, double *state, int count, int stride, int period, double gain)
{
    int i;
    double sum = 0.0;
    double max_value = 0.0;

    if (!input || !state || count <= 0 || stride <= 0 || period <= 1) {
        return 0.0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    for (i = 0; i < count; ++i) {
        int idx = i * stride;
        double a = (double)((3 * (i + 1) + 1) % period) / (double)period;
        double b = (double)((7 * i + 3) % period) / (double)period;
        double value = input[idx] * (gain + a) - b;

        if (i > 0) {
            value += 0.2 * state[idx - stride];
        }

        if (value < 0.0) {
            value *= 0.35;
        } else if (value > 1.0) {
            value = 1.0 + (value - 1.0) * 0.1;
        }

        state[idx] = value;
        sum += value;
        if (value > max_value) {
            max_value = value;
        }
    }

    const double threshold = max_value * 0.25;
    const double add_const = max_value * 0.05;
    const double mul_const = 0.95;

    i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(count - i));
        vfloat64m2_t v = __riscv_vlse64_v_f64m2(state + (ptrdiff_t)i * stride, byte_stride, vl);
        vbool32_t m = __riscv_vmflt_vf_f64m2_b32(v, threshold, vl);
        vfloat64m2_t vout = __riscv_vfadd_vf_f64m2(__riscv_vfmul_vf_f64m2(v, mul_const, vl), add_const, vl);
        __riscv_vsse64_v_f64m2_m(m, state + (ptrdiff_t)i * stride, byte_stride, vout, vl);
        i += (int)vl;
    }

    return sum / (double)count;
}
