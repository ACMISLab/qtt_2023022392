/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3968
 * Dataset record id: teacher::codenet_98300f6a0dc166e2_variant_a::grounded_direct_v1
 * sample_id: codenet_98300f6a0dc166e2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int binary_pivot_stride_reduce(const int *keys, int key_count, const int *values, int value_count, int target, int stride)
{
    int l = 0;
    int r = key_count;
    int pivot;
    int found = 0;
    int start;
    int sum = 0;

    if (!keys || !values || key_count < 0 || value_count < 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (l < r) {
        int m = l + (r - l) / 2;
        if (keys[m] < target) {
            l = m + 1;
        } else {
            r = m;
        }
    }

    pivot = l;
    if (pivot < key_count && keys[pivot] == target) {
        found = 1;
    }

    if (value_count == 0) {
        return found ? keys[pivot] : -target;
    }

    start = found ? (pivot % stride) : ((pivot > 0 ? (pivot - 1) : 0) % stride);

    for (int i = start; i < value_count; i += stride) {
        int v = *(values + i);
        if (v >= target) {
            sum += v - target;
        } else {
            sum -= (target - v);
        }
    }

    if (found) {
        sum += keys[pivot];
    } else if (pivot > 0) {
        sum += keys[pivot - 1];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int binary_pivot_stride_reduce(const int *keys, int key_count, const int *values, int value_count, int target, int stride)
{
    int l = 0;
    int r = key_count;
    int pivot;
    int found = 0;
    int start;
    int sum = 0;

    if (!keys || !values || key_count < 0 || value_count < 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (l < r) {
        int m = l + (r - l) / 2;
        if (keys[m] < target) {
            l = m + 1;
        } else {
            r = m;
        }
    }

    pivot = l;
    if (pivot < key_count && keys[pivot] == target) {
        found = 1;
    }

    if (value_count == 0) {
        return found ? keys[pivot] : -target;
    }

    start = found ? (pivot % stride) : ((pivot > 0 ? (pivot - 1) : 0) % stride);

    if (start < value_count) {
        int count = (value_count - start + stride - 1) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const int *base = values + start;
        int i = 0;

        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        if (vl > 0) {
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            for (; i + (int)vl <= count; i += (int)vl) {
                vint32m1_t vv = __riscv_vlse32_v_i32m1(base + i * stride, byte_stride, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vv, target, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vdiff, vl);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            int32_t red_out[1];
            __riscv_vse32_v_i32m1(red_out, vred, 1);
            sum += (int)red_out[0];
        }

        for (; i < count; ++i) {
            sum += base[i * stride] - target;
        }
    }

    if (found) {
        sum += keys[pivot];
    } else if (pivot > 0) {
        sum += keys[pivot - 1];
    }

    return sum;
}
