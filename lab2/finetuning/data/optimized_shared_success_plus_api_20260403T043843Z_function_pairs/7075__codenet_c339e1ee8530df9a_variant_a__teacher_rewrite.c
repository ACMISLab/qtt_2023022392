/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7075
 * Dataset record id: teacher::codenet_c339e1ee8530df9a_variant_a::grounded_direct_v1
 * sample_id: codenet_c339e1ee8530df9a_variant_a
 * split: val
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
int locate_and_reduce_stride(const int *arr, int n, int target, int stride, long long *sum_selected) {
    if (!arr || !sum_selected || n <= 0 || stride <= 0) {
        return -1;
    }

    int left = 0;
    int right = n - 1;
    long long acc = 0;

    while (right - left > 2 * stride) {
        int third = (right - left) / 3;
        int mid1 = left + third;
        int mid2 = right - third;
        int v1 = arr[mid1];
        int v2 = arr[mid2];

        for (int i = left; i <= right; i += stride) {
            int v = arr[i];
            if (v >= target) {
                acc += v;
            } else if (target - v <= stride) {
                acc += v / 2;
            }
        }

        if (v1 == target) {
            *sum_selected = acc;
            return mid1;
        }
        if (v2 == target) {
            *sum_selected = acc;
            return mid2;
        }

        if (target < v1) {
            right = mid1 - 1;
        } else if (target > v2) {
            left = mid2 + 1;
        } else {
            left = mid1 + 1;
            right = mid2 - 1;
        }
    }

    for (int i = left; i <= right; ++i) {
        int v = arr[i];
        if (v >= target) {
            acc += v;
        }
        if (v == target) {
            *sum_selected = acc;
            return i;
        }
    }

    *sum_selected = acc;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_and_reduce_stride(const int *arr, int n, int target, int stride, long long *sum_selected) {
    if (!arr || !sum_selected || n <= 0 || stride <= 0) {
        return -1;
    }

    int left = 0;
    int right = n - 1;
    long long acc = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vl32 = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl32);

    while (right - left > 2 * stride) {
        int third = (right - left) / 3;
        int mid1 = left + third;
        int mid2 = right - third;
        int v1 = arr[mid1];
        int v2 = arr[mid2];

        int steps = (right - left) / stride + 1;

        __riscv_vsetvl_e64m2(vl32);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl32);

        __riscv_vsetvl_e32m1(vl32);
        const vint32m1_t vtarget = __riscv_vmv_v_x_i32m1(target, vl32);

        for (int processed = 0; processed < steps; processed += (int)vl32) {
            unsigned int rem = (unsigned int)(steps - processed);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl32);

            const int32_t *base = (const int32_t *)(arr + left + processed * stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vl32);

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, target, vl32);
            m_ge = __riscv_vmand_mm_b32(m, m_ge, vl32);

            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, target, vl32);
            m_lt = __riscv_vmand_mm_b32(m, m_lt, vl32);

            vint32m1_t diff = __riscv_vsub_vv_i32m1(vtarget, v, vl32);
            vbool32_t m_diff = __riscv_vmsle_vx_i32m1_b32(diff, stride, vl32);
            vbool32_t m_near = __riscv_vmand_mm_b32(m_lt, m_diff, vl32);

            __riscv_vsetvl_e64m2(vl32);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl32);
            vacc = __riscv_vadd_vv_i64m2_m(m_ge, vacc, v64, vl32);

            __riscv_vsetvl_e32m1(vl32);
            vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(v, 2, vl32);

            __riscv_vsetvl_e64m2(vl32);
            vint64m2_t half64 = __riscv_vsext_vf2_i64m2(vhalf, vl32);
            vacc = __riscv_vadd_vv_i64m2_m(m_near, vacc, half64, vl32);

            __riscv_vsetvl_e32m1(vl32);
        }

        __riscv_vsetvl_e64m2(vl32);
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl32);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl32);
        acc += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

        if (v1 == target) {
            *sum_selected = acc;
            return mid1;
        }
        if (v2 == target) {
            *sum_selected = acc;
            return mid2;
        }

        if (target < v1) {
            right = mid1 - 1;
        } else if (target > v2) {
            left = mid2 + 1;
        } else {
            left = mid1 + 1;
            right = mid2 - 1;
        }
    }

    for (int i = left; i <= right; ++i) {
        int v = arr[i];
        if (v >= target) {
            acc += v;
        }
        if (v == target) {
            *sum_selected = acc;
            return i;
        }
    }

    *sum_selected = acc;
    return -1;
}
