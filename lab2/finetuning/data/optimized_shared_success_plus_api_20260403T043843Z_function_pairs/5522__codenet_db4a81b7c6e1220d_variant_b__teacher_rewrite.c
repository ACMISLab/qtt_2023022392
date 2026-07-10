/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5522
 * Dataset record id: teacher::codenet_db4a81b7c6e1220d_variant_b::grounded_direct_v1
 * sample_id: codenet_db4a81b7c6e1220d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_fp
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
void build_max_pyramid_2d(const float *src, int rows, int cols, float *pyramid, int max_levels) {
    int r, c;
    int cur_rows = rows;
    int cur_cols = cols;
    int cur_off = 0;
    int level = 1;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            pyramid[r * cols + c] = src[r * cols + c];
        }
    }

    while (level < max_levels && cur_rows > 1 && cur_cols > 1) {
        int next_rows = (cur_rows + 1) / 2;
        int next_cols = (cur_cols + 1) / 2;
        int next_off = cur_off + cur_rows * cur_cols;

        for (r = 0; r < next_rows; ++r) {
            int r0 = r << 1;
            int r1 = (r0 + 1 < cur_rows) ? (r0 + 1) : r0;

            for (c = 0; c < next_cols; ++c) {
                int c0 = c << 1;
                int c1 = (c0 + 1 < cur_cols) ? (c0 + 1) : c0;

                int i00 = cur_off + r0 * cur_cols + c0;
                int i01 = cur_off + r0 * cur_cols + c1;
                int i10 = cur_off + r1 * cur_cols + c0;
                int i11 = cur_off + r1 * cur_cols + c1;

                float m = pyramid[i00];
                if (pyramid[i01] > m) m = pyramid[i01];
                if (pyramid[i10] > m) m = pyramid[i10];
                if (pyramid[i11] > m) m = pyramid[i11];

                pyramid[next_off + r * next_cols + c] = m;
            }
        }

        cur_off = next_off;
        cur_rows = next_rows;
        cur_cols = next_cols;
        ++level;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_max_pyramid_2d(const float *src, int rows, int cols, float *pyramid, int max_levels)
{
    int r, c;
    int cur_rows = rows;
    int cur_cols = cols;
    int cur_off = 0;
    int level = 1;

    for (r = 0; r < rows; ++r) {
        const float *srow = src + r * cols;
        float *drow = pyramid + r * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(srow + c, vl);
            __riscv_vse32_v_f32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    while (level < max_levels && cur_rows > 1 && cur_cols > 1) {
        int next_rows = (cur_rows + 1) / 2;
        int next_cols = (cur_cols + 1) / 2;
        int next_off = cur_off + cur_rows * cur_cols;
        int pair_cols = cur_cols >> 1;
        int has_tail_col = cur_cols & 1;
        ptrdiff_t pair_stride = (ptrdiff_t)(2 * (int)sizeof(float));

        for (r = 0; r < next_rows; ++r) {
            int r0 = r << 1;
            int r1 = (r0 + 1 < cur_rows) ? (r0 + 1) : r0;
            const float *row0 = pyramid + cur_off + r0 * cur_cols;
            const float *row1 = pyramid + cur_off + r1 * cur_cols;
            float *dst = pyramid + next_off + r * next_cols;

            c = 0;
            while (c < pair_cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_cols - c));
                int c0 = c << 1;

                const float *row0_base = row0 + c0;
                const float *row1_base = row1 + c0;

                vfloat32m1_t r0_even = __riscv_vlse32_v_f32m1(row0_base, pair_stride, vl);
                vfloat32m1_t r0_odd = __riscv_vlse32_v_f32m1(row0_base + 1, pair_stride, vl);
                vfloat32m1_t r1_even = __riscv_vlse32_v_f32m1(row1_base, pair_stride, vl);
                vfloat32m1_t r1_odd = __riscv_vlse32_v_f32m1(row1_base + 1, pair_stride, vl);

                vfloat32m1_t row0_max = __riscv_vfmax_vv_f32m1(r0_even, r0_odd, vl);
                vfloat32m1_t row1_max = __riscv_vfmax_vv_f32m1(r1_even, r1_odd, vl);
                vfloat32m1_t out = __riscv_vfmax_vv_f32m1(row0_max, row1_max, vl);
                __riscv_vse32_v_f32m1(dst + c, out, vl);

                c += (int)vl;
            }

            if (has_tail_col) {
                int last = cur_cols - 1;
                float m = row0[last];
                float v = row1[last];
                if (v > m) m = v;
                dst[pair_cols] = m;
            }
        }

        cur_off = next_off;
        cur_rows = next_rows;
        cur_cols = next_cols;
        ++level;
    }
}
