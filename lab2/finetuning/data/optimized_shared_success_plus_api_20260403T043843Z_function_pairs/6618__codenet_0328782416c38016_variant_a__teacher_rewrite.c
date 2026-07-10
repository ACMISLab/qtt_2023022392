/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6618
 * Dataset record id: teacher::codenet_0328782416c38016_variant_a::grounded_direct_v1
 * sample_id: codenet_0328782416c38016_variant_a
 * split: val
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
int count_strided_target_segments(const int *data, int length, int segment_len, int stride, int target, int *flags) {
    if (data == 0 || flags == 0 || length <= 0 || segment_len <= 0 || stride <= 0) {
        return 0;
    }

    int span = (segment_len - 1) * stride + 1;
    if (span > length) {
        for (int i = 0; i < length; ++i) {
            flags[i] = 0;
        }
        return 0;
    }

    int hits = 0;
    int last_start = length - span;

    for (int start = 0; start <= last_start; ++start) {
        const int *base = data + start;
        int sum = 0;

        for (int j = 0; j < segment_len; ++j) {
            sum += *(base + j * stride);
        }

        if (sum == target) {
            flags[start] = 1;
            ++hits;
        } else if (sum < target) {
            flags[start] = -1;
        } else {
            flags[start] = 0;
        }
    }

    for (int i = last_start + 1; i < length; ++i) {
        flags[i] = 0;
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_target_segments(const int *data, int length, int segment_len, int stride, int target, int *flags)
{
    if (data == 0 || flags == 0 || length <= 0 || segment_len <= 0 || stride <= 0) {
        return 0;
    }

    int span = (segment_len - 1) * stride + 1;
    if (span > length) {
        for (int i = 0; i < length; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(flags + i, zeros, vl);
            i += (int)vl;
        }
        return 0;
    }

    int hits = 0;
    int last_start = length - span;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int start = 0; start <= last_start; ++start) {
        const int *base = data + start;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)segment_len);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;

        for (int j = 0; j < segment_len; j += (int)vlmax) {
            size_t remaining = (size_t)(segment_len - j);
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            const int32_t *ptr = (const int32_t *)(base + (ptrdiff_t)j * (ptrdiff_t)stride);
            vint32m1_t vs = __riscv_vlse32_v_i32m1_m(active, ptr, byte_stride, vlmax);
            vint32m1_t vaddend = __riscv_vmerge_vvm_i32m1(vzero, vs, active, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vaddend, vlmax);
        }

        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int sum = __riscv_vmv_x_s_i32m1_i32(vres);

        if (sum == target) {
            flags[start] = 1;
            ++hits;
        } else if (sum < target) {
            flags[start] = -1;
        } else {
            flags[start] = 0;
        }
    }

    for (int i = last_start + 1; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flags + i, zeros, vl);
        i += (int)vl;
    }

    return hits;
}
