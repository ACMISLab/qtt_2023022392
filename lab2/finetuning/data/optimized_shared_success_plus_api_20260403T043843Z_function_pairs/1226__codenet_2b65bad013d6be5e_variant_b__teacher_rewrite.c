/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1226
 * Dataset record id: teacher::codenet_2b65bad013d6be5e_variant_b::grounded_direct_v1
 * sample_id: codenet_2b65bad013d6be5e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int accumulate_rewound_neighborhood(const float *src, int rows, int cols, int src_stride, float *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        float *drow = dst + r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            drow[c] = 0.0f;
        }
    }

    for (int r = rows - 1; r >= 0; --r) {
        const float *row0 = src + r * src_stride;
        const float *row_up = (r > 0) ? (src + (r - 1) * src_stride) : row0;
        const float *row_dn = (r + 1 < rows) ? (src + (r + 1) * src_stride) : row0;
        float *drow = dst + r * dst_stride;

        int c = 0;
        for (; c + 3 < cols; c += 4) {
            for (int k = 0; k < 4; ++k) {
                int x = c + k;
                int xl = (x > 0) ? x - 1 : x;
                int xr = (x + 1 < cols) ? x + 1 : x;
                float s = row0[x];
                s += row_up[xl] + row_up[x] + row_up[xr];
                s += row0[xl] + row0[xr];
                s += row_dn[xl] + row_dn[x] + row_dn[xr];
                drow[x] = s;
            }
        }

        for (; c < cols; ++c) {
            int xl = (c > 0) ? c - 1 : c;
            int xr = (c + 1 < cols) ? c + 1 : c;
            float s = row0[c];
            s += row_up[xl] + row_up[c] + row_up[xr];
            s += row0[xl] + row0[xr];
            s += row_dn[xl] + row_dn[c] + row_dn[xr];
            drow[c] = s;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_rewound_neighborhood(const float *src, int rows, int cols, int src_stride, float *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        float *drow = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(drow + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int r = rows - 1; r >= 0; --r) {
        const float *row0 = src + r * src_stride;
        const float *row_up = (r > 0) ? (src + (r - 1) * src_stride) : row0;
        const float *row_dn = (r + 1 < rows) ? (src + (r + 1) * src_stride) : row0;
        float *drow = dst + r * dst_stride;

        {
            int x = 0;
            int xl = 0;
            int xr = (cols > 1) ? 1 : 0;
            float s = row0[x];
            s += row_up[xl] + row_up[x] + row_up[xr];
            s += row0[xl] + row0[xr];
            s += row_dn[xl] + row_dn[x] + row_dn[xr];
            drow[x] = s;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vfloat32m1_t up_l = __riscv_vle32_v_f32m1(row_up + c - 1, vl);
            vfloat32m1_t up_c = __riscv_vle32_v_f32m1(row_up + c, vl);
            vfloat32m1_t up_r = __riscv_vle32_v_f32m1(row_up + c + 1, vl);
            vfloat32m1_t m_l = __riscv_vle32_v_f32m1(row0 + c - 1, vl);
            vfloat32m1_t m_c = __riscv_vle32_v_f32m1(row0 + c, vl);
            vfloat32m1_t m_r = __riscv_vle32_v_f32m1(row0 + c + 1, vl);
            vfloat32m1_t dn_l = __riscv_vle32_v_f32m1(row_dn + c - 1, vl);
            vfloat32m1_t dn_c = __riscv_vle32_v_f32m1(row_dn + c, vl);
            vfloat32m1_t dn_r = __riscv_vle32_v_f32m1(row_dn + c + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(up_l, up_c, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, up_r, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m_l, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m_c, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m_r, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, dn_l, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, dn_c, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, dn_r, vl);

            __riscv_vse32_v_f32m1(drow + c, sum, vl);
            c += (int)vl;
        }

        if (cols > 1) {
            int x = cols - 1;
            int xl = x - 1;
            int xr = x;
            float s = row0[x];
            s += row_up[xl] + row_up[x] + row_up[xr];
            s += row0[xl] + row0[xr];
            s += row_dn[xl] + row_dn[x] + row_dn[xr];
            drow[x] = s;
        }
    }

    return 0;
}
