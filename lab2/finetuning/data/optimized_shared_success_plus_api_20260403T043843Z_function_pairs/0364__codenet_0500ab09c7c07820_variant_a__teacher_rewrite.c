/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0364
 * Dataset record id: teacher::codenet_0500ab09c7c07820_variant_a::grounded_direct_v1
 * sample_id: codenet_0500ab09c7c07820_variant_a
 * split: train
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
float bisearch_stride_update(const int *sorted_keys, const float *input, float *state, int n, int key, int stride)
{
    int left = 0;
    int right = n - 1;
    int hit = -1;
    float total = 0.0f;

    if (n <= 0) return 0.0f;
    if (stride <= 0) stride = 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        int v = sorted_keys[mid];
        if (v == key) {
            hit = mid;
            break;
        } else if (key > v) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    if (hit >= 0) {
        int i = hit % stride;
        while (i < n) {
            const float *pin = input + i;
            float *pstate = state + i;
            if (i <= hit) {
                *pstate = *pstate + *pin;
            } else {
                *pstate = *pstate - 0.5f * (*pin);
            }
            total += *pstate;
            i += stride;
        }
    } else {
        int i = 0;
        while (i < n) {
            const float *pin = input + i;
            float *pstate = state + i;
            if (*pin >= 0.0f) {
                *pstate = *pstate + 0.25f * (*pin);
            } else {
                *pstate = *pstate - 0.25f * (*pin);
            }
            total += *pstate;
            i += stride;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float bisearch_stride_update(const int *sorted_keys, const float *input, float *state, int n, int key, int stride)
{
    int left = 0;
    int right = n - 1;
    int hit = -1;
    float total = 0.0f;

    if (n <= 0) return 0.0f;
    if (stride <= 0) stride = 1;

    while (left <= right) {
        int mid = left + (right - left) / 2;
        int v = sorted_keys[mid];
        if (v == key) {
            hit = mid;
            break;
        } else if (key > v) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    if (stride == 1) {
        if (hit >= 0) {
            int i = 0;
            int n1 = hit + 1;
            while (i < n1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
                vfloat32m1_t vin = __riscv_vle32_v_f32m1(input + i, vl);
                vfloat32m1_t vst = __riscv_vle32_v_f32m1(state + i, vl);
                vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vst, vin, vl);
                __riscv_vse32_v_f32m1(state + i, vout, vl);

                vfloat32m1_t vtot = __riscv_vfmv_v_f_f32m1(total, 1);
                vtot = __riscv_vfredosum_vs_f32m1_f32m1(vout, vtot, vl);
                total = __riscv_vfmv_f_s_f32m1_f32(vtot);

                i += (int)vl;
            }

            i = hit + 1;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vfloat32m1_t vin = __riscv_vle32_v_f32m1(input + i, vl);
                vfloat32m1_t vst = __riscv_vle32_v_f32m1(state + i, vl);
                vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vin, -0.5f, vl);
                vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vst, vscaled, vl);
                __riscv_vse32_v_f32m1(state + i, vout, vl);

                vfloat32m1_t vtot = __riscv_vfmv_v_f_f32m1(total, 1);
                vtot = __riscv_vfredosum_vs_f32m1_f32m1(vout, vtot, vl);
                total = __riscv_vfmv_f_s_f32m1_f32(vtot);

                i += (int)vl;
            }
        } else {
            int i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vfloat32m1_t vin = __riscv_vle32_v_f32m1(input + i, vl);
                vfloat32m1_t vst = __riscv_vle32_v_f32m1(state + i, vl);
                vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vin, vl);
                vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vabs, 0.25f, vl);
                vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vst, vscaled, vl);
                __riscv_vse32_v_f32m1(state + i, vout, vl);

                vfloat32m1_t vtot = __riscv_vfmv_v_f_f32m1(total, 1);
                vtot = __riscv_vfredosum_vs_f32m1_f32m1(vout, vtot, vl);
                total = __riscv_vfmv_f_s_f32m1_f32(vtot);

                i += (int)vl;
            }
        }

        return total;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    if (hit >= 0) {
        int start = hit % stride;
        int total_steps = ((n - 1 - start) / stride) + 1;
        int le_steps = ((hit - start) / stride) + 1;
        int step = 0;

        while (step < le_steps) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(le_steps - step));
            const float *pin = input + start + step * stride;
            float *pstate = state + start + step * stride;

            vfloat32m1_t vin = __riscv_vlse32_v_f32m1(pin, byte_stride, vl);
            vfloat32m1_t vst = __riscv_vlse32_v_f32m1(pstate, byte_stride, vl);
            vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vst, vin, vl);
            __riscv_vsse32_v_f32m1(pstate, byte_stride, vout, vl);

            vfloat32m1_t vtot = __riscv_vfmv_v_f_f32m1(total, 1);
            vtot = __riscv_vfredosum_vs_f32m1_f32m1(vout, vtot, vl);
            total = __riscv_vfmv_f_s_f32m1_f32(vtot);

            step += (int)vl;
        }

        while (step < total_steps) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total_steps - step));
            const float *pin = input + start + step * stride;
            float *pstate = state + start + step * stride;

            vfloat32m1_t vin = __riscv_vlse32_v_f32m1(pin, byte_stride, vl);
            vfloat32m1_t vst = __riscv_vlse32_v_f32m1(pstate, byte_stride, vl);
            vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vin, -0.5f, vl);
            vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vst, vscaled, vl);
            __riscv_vsse32_v_f32m1(pstate, byte_stride, vout, vl);

            vfloat32m1_t vtot = __riscv_vfmv_v_f_f32m1(total, 1);
            vtot = __riscv_vfredosum_vs_f32m1_f32m1(vout, vtot, vl);
            total = __riscv_vfmv_f_s_f32m1_f32(vtot);

            step += (int)vl;
        }
    } else {
        int total_steps = ((n - 1) / stride) + 1;
        int step = 0;

        while (step < total_steps) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total_steps - step));
            const float *pin = input + step * stride;
            float *pstate = state + step * stride;

            vfloat32m1_t vin = __riscv_vlse32_v_f32m1(pin, byte_stride, vl);
            vfloat32m1_t vst = __riscv_vlse32_v_f32m1(pstate, byte_stride, vl);
            vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vin, vl);
            vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vabs, 0.25f, vl);
            vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vst, vscaled, vl);
            __riscv_vsse32_v_f32m1(pstate, byte_stride, vout, vl);

            vfloat32m1_t vtot = __riscv_vfmv_v_f_f32m1(total, 1);
            vtot = __riscv_vfredosum_vs_f32m1_f32m1(vout, vtot, vl);
            total = __riscv_vfmv_f_s_f32m1_f32(vtot);

            step += (int)vl;
        }
    }

    return total;
}
