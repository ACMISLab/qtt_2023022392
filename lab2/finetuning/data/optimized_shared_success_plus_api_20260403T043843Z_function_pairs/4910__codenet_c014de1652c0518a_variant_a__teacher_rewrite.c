/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4910
 * Dataset record id: teacher::codenet_c014de1652c0518a_variant_a::grounded_direct_v1
 * sample_id: codenet_c014de1652c0518a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int split_stride_prefix_delta(const float *src, int n, int stride, unsigned int selector, float *dst, int dst_cap)
{
    float left[128];
    float right[128];
    int i;
    int limit = n;
    int lc = 0;
    int rc = 0;
    int left_drops = 0;
    int right_rises = 0;
    int produced;
    float left_sum = 0.0f;
    float right_sum = 0.0f;
    unsigned int bits = selector;

    if (src == 0 || dst == 0) return 0;
    if (limit < 0) limit = 0;
    if (limit > 128) limit = 128;
    if (stride <= 0) stride = 1;
    if (dst_cap < 0) dst_cap = 0;

    for (i = 0; i < 128; ++i) {
        left[i] = 0.0f;
        right[i] = 0.0f;
    }

    for (i = 0; i < limit; ++i, bits >>= 1) {
        float v = src[i * stride];
        if ((bits & 1u) != 0u) {
            left[lc++] = v;
        } else {
            right[rc++] = v;
        }
    }

    for (i = 1; i < lc; ++i) {
        if (left[i] < left[i - 1]) {
            ++left_drops;
        }
    }

    for (i = 1; i < rc; ++i) {
        if (right[i] > right[i - 1]) {
            ++right_rises;
        }
    }

    produced = lc < rc ? lc : rc;
    if (produced > dst_cap) produced = dst_cap;

    for (i = 0; i < produced; ++i) {
        left_sum += left[i];
        right_sum += right[i];
        if (left_sum >= right_sum) {
            dst[i] = left_sum - right_sum;
        } else {
            dst[i] = -(right_sum - left_sum);
        }
    }

    return produced + left_drops - right_rises;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_stride_prefix_delta(const float *src, int n, int stride, unsigned int selector, float *dst, int dst_cap)
{
    float left[128];
    float right[128];
    float gathered[128];
    int i;
    int limit = n;
    int lc = 0;
    int rc = 0;
    int left_drops = 0;
    int right_rises = 0;
    int produced;
    float left_sum = 0.0f;
    float right_sum = 0.0f;
    unsigned int bits = selector;

    if (src == 0 || dst == 0) return 0;
    if (limit < 0) limit = 0;
    if (limit > 128) limit = 128;
    if (stride <= 0) stride = 1;
    if (dst_cap < 0) dst_cap = 0;

    if (limit > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
        int idx = 0;
        while (idx < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - idx));
            vfloat32m1_t vv = __riscv_vlse32_v_f32m1(src + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);
            __riscv_vse32_v_f32m1(gathered + idx, vv, vl);
            idx += (int)vl;
        }
    }

    for (i = 0; i < limit; ++i, bits >>= 1) {
        float v = gathered[i];
        if ((bits & 1u) != 0u) {
            left[lc++] = v;
        } else {
            right[rc++] = v;
        }
    }

    if (lc > 1) {
        int idx = 1;
        while (idx < lc) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lc - idx));
            vfloat32m1_t cur = __riscv_vle32_v_f32m1(left + idx, vl);
            vfloat32m1_t prev = __riscv_vle32_v_f32m1(left + idx - 1, vl);
            vbool32_t m = __riscv_vmflt_vv_f32m1_b32(cur, prev, vl);
            left_drops += (int)__riscv_vcpop_m_b32(m, vl);
            idx += (int)vl;
        }
    }

    if (rc > 1) {
        int idx = 1;
        while (idx < rc) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rc - idx));
            vfloat32m1_t cur = __riscv_vle32_v_f32m1(right + idx, vl);
            vfloat32m1_t prev = __riscv_vle32_v_f32m1(right + idx - 1, vl);
            vbool32_t m = __riscv_vmfgt_vv_f32m1_b32(cur, prev, vl);
            right_rises += (int)__riscv_vcpop_m_b32(m, vl);
            idx += (int)vl;
        }
    }

    produced = lc < rc ? lc : rc;
    if (produced > dst_cap) produced = dst_cap;

    for (i = 0; i < produced; ++i) {
        left_sum += left[i];
        right_sum += right[i];
        dst[i] = left_sum - right_sum;
    }

    return produced + left_drops - right_rises;
}
