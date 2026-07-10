/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3662
 * Dataset record id: teacher::codenet_8c4d0bd931d22ce0_variant_a::grounded_direct_v1
 * sample_id: codenet_8c4d0bd931d22ce0_variant_a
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
long long extract_stride_minima(const int *arr, int size, int block, int stride, int *out, int out_cap, int *out_len)
{
    if (out_len != 0) {
        *out_len = 0;
    }
    if (arr == 0 || out == 0 || out_len == 0 || size <= 0 || block <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    int write = 0;
    long long sum = 0;

    for (int base = 0; base < size && write < out_cap; base += block) {
        int end = base + block;
        if (end > size) {
            end = size;
        }

        int min_idx = -1;
        for (int j = base; j < end; j += stride) {
            if (min_idx < 0 || arr[j] < arr[min_idx]) {
                min_idx = j;
            }
        }

        if (min_idx < 0) {
            for (int j = base; j < end; ++j) {
                if (min_idx < 0 || arr[j] < arr[min_idx]) {
                    min_idx = j;
                }
            }
        }

        int v = arr[min_idx];
        if (v > 0 && (min_idx - base) >= stride) {
            v -= arr[min_idx - stride] / 8;
        }
        if (v < 0) {
            v = 0;
        }

        out[write++] = v;
        sum += v;
    }

    for (int i = 1; i < write; ++i) {
        if (out[i] > out[i - 1] + 100) {
            int adjusted = out[i - 1] + 100;
            sum += (long long)adjusted - out[i];
            out[i] = adjusted;
        }
    }

    *out_len = write;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long extract_stride_minima(const int *arr, int size, int block, int stride, int *out, int out_cap, int *out_len)
{
    if (out_len != 0) {
        *out_len = 0;
    }
    if (arr == 0 || out == 0 || out_len == 0 || size <= 0 || block <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    int write = 0;
    long long sum = 0;

    for (int base = 0; base < size && write < out_cap; base += block) {
        int end = base + block;
        if (end > size) {
            end = size;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        int strided_count = (end - base + stride - 1) / stride;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)strided_count);
        vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

        int p = 0;
        while (p < strided_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(strided_count - p));
            const int *start_ptr = arr + base + p * stride;
            vint32m1_t vx = __riscv_vlse32_v_i32m1(start_ptr, byte_stride, vl);
            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vx, vl);
            p += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vinit, vlmax);
        int32_t min_lane[1];
        __riscv_vse32_v_i32m1(min_lane, vred, 1);
        int min_val = (int)min_lane[0];

        int min_idx = base;
        p = 0;
        while (p < strided_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(strided_count - p));
            const int *start_ptr = arr + base + p * stride;
            vint32m1_t vx = __riscv_vlse32_v_i32m1(start_ptr, byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vx, min_val, vl);
            long first = __riscv_vfirst_m_b32(meq, vl);
            if (first >= 0) {
                min_idx = base + (p + (int)first) * stride;
                break;
            }
            p += (int)vl;
        }

        int v = min_val;
        if (v > 0 && (min_idx - base) >= stride) {
            v -= arr[min_idx - stride] / 8;
        }
        if (v < 0) {
            v = 0;
        }

        out[write++] = v;
        sum += (long long)v;
    }

    for (int i = 1; i < write; ++i) {
        if (out[i] > out[i - 1] + 100) {
            int adjusted = out[i - 1] + 100;
            sum += (long long)adjusted - out[i];
            out[i] = adjusted;
        }
    }

    *out_len = write;
    return sum;
}
