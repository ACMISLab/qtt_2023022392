/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1344
 * Dataset record id: teacher::codenet_30187a8a38b1c6a6_variant_a::grounded_direct_v1
 * sample_id: codenet_30187a8a38b1c6a6_variant_a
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
int scan_stride_match_and_reduce(int *arr, int n, int key, int stride, int threshold, int *sum_out) {
    int sum = 0;

    if (stride <= 0) {
        stride = 1;
    }
    if (n <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return -1;
    }

    if (key == 10) {
        for (int j = 0; j < n; j += stride) {
            if (arr[j] < threshold) {
                arr[j] += threshold - arr[j];
            }
            sum += arr[j];
        }
        if (sum_out) {
            *sum_out = sum;
        }
        return 0;
    }

    for (int j = 0; j < n; j += stride) {
        int v = arr[j];
        if (v == key) {
            if (sum_out) {
                *sum_out = sum;
            }
            return j;
        }
        if (v < threshold) {
            arr[j] = v + 1;
        }
        sum += arr[j];
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_stride_match_and_reduce(int *arr, int n, int key, int stride, int threshold, int *sum_out)
{
    if (stride <= 0) {
        stride = 1;
    }
    if (n <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return -1;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    if (key == 10) {
        int i = 0;
        for (; i + (int)vl <= count; i += (int)vl) {
            ptrdiff_t off = (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)arr + off, byte_stride, vl);
            v = __riscv_vmax_vx_i32m1(v, (int32_t)threshold, vl);
            __riscv_vsse32_v_i32m1((int32_t *)arr + off, byte_stride, v, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, v0, vl);
        int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

        for (int j = i * stride; j < n; j += stride) {
            int v = arr[j];
            if (v < threshold) {
                v = threshold;
                arr[j] = v;
            }
            sum += v;
        }
        if (sum_out) {
            *sum_out = sum;
        }
        return 0;
    }

    int i = 0;
    for (; i + (int)vl <= count; i += (int)vl) {
        ptrdiff_t off = (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)arr + off, byte_stride, vl);

        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)key, vl);
        if (__riscv_vfirst_m_b32(m_eq, vl) >= 0) {
            break;
        }

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, (int32_t)threshold, vl);
        vint32m1_t vinc = __riscv_vadd_vx_i32m1(v, 1, vl);
        vint32m1_t vupd = __riscv_vmerge_vvm_i32m1(vinc, v, m_lt, vl);
        __riscv_vsse32_v_i32m1((int32_t *)arr + off, byte_stride, vupd, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vupd, vl);
    }

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, v0, vl);
    int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    for (int j = i * stride; j < n; j += stride) {
        int val = arr[j];
        if (val == key) {
            if (sum_out) {
                *sum_out = sum;
            }
            return j;
        }
        if (val < threshold) {
            val = val + 1;
            arr[j] = val;
        }
        sum += val;
    }

    if (sum_out) {
        *sum_out = sum;
    }
    return -1;
}
