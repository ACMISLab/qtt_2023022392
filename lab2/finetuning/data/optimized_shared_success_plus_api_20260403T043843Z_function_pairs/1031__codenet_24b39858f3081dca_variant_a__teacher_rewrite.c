/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1031
 * Dataset record id: teacher::codenet_24b39858f3081dca_variant_a::grounded_direct_v1
 * sample_id: codenet_24b39858f3081dca_variant_a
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
int lower_bound_strided_residual(const int *array, int leng, int searchX, int stride, int *residual_sum)
{
    int left = 0;
    int right = leng;
    int base;
    int idx;
    int sum = 0;

    if (array == 0 || residual_sum == 0 || leng <= 0 || stride <= 0) {
        return -1;
    }

    while (left < right) {
        int mid = left + (right - left) / 2;
        int v = *(array + mid);
        if (v < searchX) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    base = left % stride;
    idx = base;
    while (idx < leng) {
        int v = array[idx];
        if (idx < left) {
            sum -= v;
        } else if (v > searchX) {
            sum += v - searchX;
        } else {
            sum += searchX - v;
        }
        idx += stride;
    }

    *residual_sum = sum;
    if (left < leng && array[left] == searchX) {
        return left;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lower_bound_strided_residual(const int *array, int leng, int searchX, int stride, int *residual_sum)
{
    int left = 0;
    int right = leng;
    int sum = 0;

    if (array == 0 || residual_sum == 0 || leng <= 0 || stride <= 0) {
        return -1;
    }

    while (left < right) {
        int mid = left + (right - left) / 2;
        int v = *(array + mid);
        if (v < searchX) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    int base = left % stride;
    if (base < leng) {
        int count = ((leng - 1 - base) / stride) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        int t_first_ge = 0;
        if (left > base) {
            t_first_ge = (left - base + stride - 1) / stride;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(array + base + i * stride), byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vt = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vbool32_t m_lt_left = __riscv_vmsltu_vx_u32m1_b32(vt, (uint32_t)t_first_ge, vl);

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, (int32_t)searchX, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg, vl);

            vint32m1_t vcontrib =
                __riscv_vmerge_vvm_i32m1(vabs, __riscv_vneg_v_i32m1(v, vl), m_lt_left, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

            i += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    *residual_sum = sum;
    if (left < leng && array[left] == searchX) {
        return left;
    }
    return -1;
}
