/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3017
 * Dataset record id: teacher::codenet_6fe2c054d5041d9c_variant_a::grounded_direct_v1
 * sample_id: codenet_6fe2c054d5041d9c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int find_floor_index_with_strided_reduction(const int *arr, int n, int target, int stride, int *window_sum) {
    if (arr == 0 || window_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    if (arr[0] > target) {
        *window_sum = 0;
        return -1;
    }

    int lo = 0;
    int hi = n - 1;

    if (arr[hi * stride] > target) {
        for (int iter = 0; iter < n && hi - lo > 1; ++iter) {
            int mid = lo + (hi - lo) / 2;
            int v = arr[mid * stride];
            if (v <= target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    } else {
        lo = hi;
    }

    int start = lo - 2;
    if (start < 0) {
        start = 0;
    }
    int end = lo + 2;
    if (end >= n) {
        end = n - 1;
    }

    int sum = 0;
    for (int i = start; i <= end; ++i) {
        int v = arr[i * stride];
        if (v <= target) {
            sum += v;
        } else {
            sum -= (v - target);
        }
    }

    *window_sum = sum;
    return lo;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_floor_index_with_strided_reduction(const int *arr, int n, int target, int stride, int *window_sum)
{
    if (arr == 0 || window_sum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    if (arr[0] > target) {
        *window_sum = 0;
        return -1;
    }

    int lo = 0;
    int hi = n - 1;

    if (arr[hi * stride] > target) {
        for (int iter = 0; iter < n && hi - lo > 1; ++iter) {
            int mid = lo + (hi - lo) / 2;
            int v = arr[mid * stride];
            if (v <= target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    } else {
        lo = hi;
    }

    int start = lo - 2;
    if (start < 0) {
        start = 0;
    }
    int end = lo + 2;
    if (end >= n) {
        end = n - 1;
    }

    int count = end - start + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    const int *base = arr + start * stride;
    vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

    vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vs, target, vl);
    vuint32m1_t zero_u = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t mask_u = __riscv_vmerge_vxm_u32m1(zero_u, 1u, mask_gt, vl);
    vint32m1_t mask_i = __riscv_vreinterpret_v_u32m1_i32m1(mask_u);

    vint32m1_t mask_target = __riscv_vmul_vx_i32m1(mask_i, target, vl);
    vint32m1_t mask_v = __riscv_vmul_vv_i32m1(vs, mask_i, vl);
    vint32m1_t mask_v2 = __riscv_vadd_vv_i32m1(mask_v, mask_v, vl);

    vint32m1_t contrib = __riscv_vadd_vv_i32m1(vs, mask_target, vl);
    contrib = __riscv_vsub_vv_i32m1(contrib, mask_v2, vl);

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(contrib, __riscv_vmv_v_x_i32m1(0, vl), vl);
    int sum = __riscv_vmv_x_s_i32m1_i32(red);

    *window_sum = sum;
    return lo;
}
