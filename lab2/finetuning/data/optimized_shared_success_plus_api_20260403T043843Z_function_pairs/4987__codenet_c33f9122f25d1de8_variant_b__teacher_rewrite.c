/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4987
 * Dataset record id: teacher::codenet_c33f9122f25d1de8_variant_b::grounded_direct_v1
 * sample_id: codenet_c33f9122f25d1de8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_stable_tiles(const float *matrix, int rows, int cols, int stride, float min_avg, float max_variation) {
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols || max_variation < 0.0f) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r + 1 < rows; ++r) {
        const float *row0 = matrix + r * stride;
        const float *row1 = matrix + (r + 1) * stride;
        for (int c = 0; c + 1 < cols; ++c) {
            float a = row0[c];
            float b = row0[c + 1];
            float d = row1[c];
            float e = row1[c + 1];

            float sum = a + b + d + e;
            float avg = sum * 0.25f;

            float min_v = a;
            if (b < min_v) min_v = b;
            if (d < min_v) min_v = d;
            if (e < min_v) min_v = e;

            float max_v = a;
            if (b > max_v) max_v = b;
            if (d > max_v) max_v = d;
            if (e > max_v) max_v = e;

            if (avg >= min_avg && (max_v - min_v) <= max_variation) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stable_tiles(const float *matrix, int rows, int cols, int stride, float min_avg, float max_variation)
{
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols || max_variation < 0.0f) {
        return 0;
    }

    const int tile_cols = cols - 1;
    size_t vl_step = __riscv_vsetvl_e32m1((size_t)tile_cols);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_step);

    for (int r = 0; r + 1 < rows; ++r) {
        const float *row0 = matrix + (ptrdiff_t)r * (ptrdiff_t)stride;
        const float *row1 = row0 + stride;
        int c = 0;

        while (c < tile_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(tile_cols - c));

            vfloat32m1_t va = __riscv_vle32_v_f32m1(row0 + c, vl);
            vfloat32m1_t vb = __riscv_vle32_v_f32m1(row0 + c + 1, vl);
            vfloat32m1_t vd = __riscv_vle32_v_f32m1(row1 + c, vl);
            vfloat32m1_t ve = __riscv_vle32_v_f32m1(row1 + c + 1, vl);

            vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(va, vb, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, vd, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, ve, vl);
            vfloat32m1_t vavg = __riscv_vfmul_vf_f32m1(vsum, 0.25f, vl);

            vfloat32m1_t vmin = __riscv_vfmin_vv_f32m1(va, vb, vl);
            vmin = __riscv_vfmin_vv_f32m1(vmin, vd, vl);
            vmin = __riscv_vfmin_vv_f32m1(vmin, ve, vl);

            vfloat32m1_t vmax = __riscv_vfmax_vv_f32m1(va, vb, vl);
            vmax = __riscv_vfmax_vv_f32m1(vmax, vd, vl);
            vmax = __riscv_vfmax_vv_f32m1(vmax, ve, vl);

            vfloat32m1_t vvar = __riscv_vfsub_vv_f32m1(vmax, vmin, vl);
            vbool32_t m_avg = __riscv_vmfge_vf_f32m1_b32(vavg, min_avg, vl);
            vbool32_t m_var = __riscv_vmfle_vf_f32m1_b32(vvar, max_variation, vl);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_avg, m_var, vl);

            vacc = __riscv_vadd_vx_i32m1_m(m_ok, vacc, 1, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_step);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_step);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
