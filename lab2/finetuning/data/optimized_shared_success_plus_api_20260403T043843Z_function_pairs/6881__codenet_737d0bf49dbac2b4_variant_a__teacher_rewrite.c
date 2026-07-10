/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6881
 * Dataset record id: teacher::codenet_737d0bf49dbac2b4_variant_a::grounded_direct_v1
 * sample_id: codenet_737d0bf49dbac2b4_variant_a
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
int build_stride_min_pyramid(const int *src, int n, int stride, int *pyramid, int *level_sizes, int max_levels) {
    if (src == 0 || pyramid == 0 || level_sizes == 0 || n <= 0 || stride <= 0 || max_levels <= 0) {
        return 0;
    }

    int base_count = 0;
    for (int i = 0; i < n; i += stride) {
        pyramid[base_count] = *(src + i);
        ++base_count;
    }
    if (base_count == 0) {
        return 0;
    }

    level_sizes[0] = base_count;
    int levels = 1;
    int read_offset = 0;
    int write_offset = base_count;

    while (levels < max_levels && level_sizes[levels - 1] > 1) {
        int prev_count = level_sizes[levels - 1];
        int curr_count = (prev_count + 1) / 2;
        level_sizes[levels] = curr_count;

        for (int i = 0; i < curr_count; ++i) {
            int left_pos = read_offset + (i << 1);
            int best = pyramid[left_pos];
            int right_pos = left_pos + 1;

            if (right_pos < read_offset + prev_count && pyramid[right_pos] < best) {
                best = pyramid[right_pos];
            }

            pyramid[write_offset + i] = best;
        }

        read_offset = write_offset;
        write_offset += curr_count;
        ++levels;
    }

    return levels;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_min_pyramid(const int *src, int n, int stride, int *pyramid, int *level_sizes, int max_levels)
{
    if (src == 0 || pyramid == 0 || level_sizes == 0 || n <= 0 || stride <= 0 || max_levels <= 0) {
        return 0;
    }

    int base_count = (n + stride - 1) / stride;
    if (base_count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int copied = 0;
    while (copied < base_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(base_count - copied));
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(src + copied * stride), byte_stride, vl);
        __riscv_vse32_v_i32m1((int32_t *)(pyramid + copied), vs, vl);
        copied += (int)vl;
    }

    level_sizes[0] = base_count;
    int levels = 1;
    int read_offset = 0;
    int write_offset = base_count;

    while (levels < max_levels && level_sizes[levels - 1] > 1) {
        int prev_count = level_sizes[levels - 1];
        int curr_count = (prev_count + 1) / 2;
        level_sizes[levels] = curr_count;

        int *prev = pyramid + read_offset;
        int *out = pyramid + write_offset;
        int pairs = prev_count >> 1;
        ptrdiff_t pair_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

        int i = 0;
        while (i < pairs) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - i));
            const int *base = prev + (i << 1);
            vint32m1_t v0 = __riscv_vlse32_v_i32m1((const int32_t *)base, pair_stride, vl);
            vint32m1_t v1 = __riscv_vlse32_v_i32m1((const int32_t *)(base + 1), pair_stride, vl);
            vint32m1_t vmn = __riscv_vmin_vv_i32m1(v0, v1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + i), vmn, vl);
            i += (int)vl;
        }

        if (prev_count & 1) {
            out[curr_count - 1] = prev[prev_count - 1];
        }

        read_offset = write_offset;
        write_offset += curr_count;
        ++levels;
    }

    return levels;
}
