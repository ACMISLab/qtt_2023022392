/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6553
 * Dataset record id: teacher::codenet_1fe087ec3a6d3edb_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1fe087ec3a6d3edb_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
double stride_insertion_clip_reduce(double *arr, int n, int stride, double clip, double decay) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }
    if (clip < 0.0) {
        clip = -clip;
    }

    int i = stride;
    double total = 0.0;

    while (i < n) {
        double value = arr[i];
        int j = i - stride;

        while (j >= 0 && value < arr[j]) {
            arr[j + stride] = arr[j] * decay;
            j -= stride;
        }

        arr[j + stride] = value;

        if (arr[j + stride] > clip) {
            arr[j + stride] = clip;
        } else if (arr[j + stride] < -clip) {
            arr[j + stride] = -clip;
        }

        total += arr[j + stride];
        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double stride_insertion_clip_reduce(double *arr, int n, int stride, double clip, double decay)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }
    if (clip < 0.0) {
        clip = -clip;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    int i = stride;
    double total = 0.0;

    while (i < n) {
        double value = arr[i];
        int j = i - stride;

        while (j >= 0 && value < arr[j]) {
            int count = j / stride + 1;
            size_t vl = __riscv_vsetvl_e64m1((size_t)count);
            int start = j - (int)((vl - 1) * (size_t)stride);
            double *base = arr + start;

            vfloat64m1_t v = __riscv_vlse64_v_f64m1(base, byte_stride, vl);
            vbool64_t mgt = __riscv_vmfgt_vf_f64m1_b64(v, value, vl);
            long first = __riscv_vfirst_m_b64(mgt, vl);

            if (first < 0) {
                break;
            }

            size_t first_u = (size_t)first;
            size_t move_count = vl - first_u;
            double *move_base = base + (ptrdiff_t)first_u * (ptrdiff_t)stride;

            size_t move_vl = __riscv_vsetvl_e64m1(move_count);
            vfloat64m1_t vmove = __riscv_vlse64_v_f64m1(move_base, byte_stride, move_vl);
            vmove = __riscv_vfmul_vf_f64m1(vmove, decay, move_vl);
            __riscv_vsse64_v_f64m1(move_base + stride, byte_stride, vmove, move_vl);

            j = (int)((move_base - arr) - stride);
            if (first_u != 0) {
                break;
            }
        }

        arr[j + stride] = value;

        if (arr[j + stride] > clip) {
            arr[j + stride] = clip;
        } else if (arr[j + stride] < -clip) {
            arr[j + stride] = -clip;
        }

        total += arr[j + stride];
        i += stride;
    }

    return total;
}
