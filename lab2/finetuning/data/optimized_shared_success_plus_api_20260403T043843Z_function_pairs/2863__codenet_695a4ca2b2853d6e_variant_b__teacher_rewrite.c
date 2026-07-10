/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2863
 * Dataset record id: teacher::codenet_695a4ca2b2853d6e_variant_b::grounded_direct_v1
 * sample_id: codenet_695a4ca2b2853d6e_variant_b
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
int build_stable_region_prefix(const float *grid, int rows, int cols, float tolerance, int *prefix) {
    if (!grid || !prefix || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            prefix[base + c] = 1;
        }
    }

    for (int c = 0; c < cols; ++c) {
        prefix[c] = 0;
        prefix[(rows - 1) * cols + c] = 0;
    }
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        prefix[base] = 0;
        prefix[base + cols - 1] = 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int base = r * cols;
        for (int c = 1; c < cols - 1; ++c) {
            int idx = base + c;
            float center = grid[idx];
            float d;

            d = center - grid[idx - 1];
            if (d < 0.0f) d = -d;
            if (d > tolerance) {
                prefix[idx] = 0;
                continue;
            }

            d = center - grid[idx + 1];
            if (d < 0.0f) d = -d;
            if (d > tolerance) {
                prefix[idx] = 0;
                continue;
            }

            d = center - grid[idx - cols];
            if (d < 0.0f) d = -d;
            if (d > tolerance) {
                prefix[idx] = 0;
                continue;
            }

            d = center - grid[idx + cols];
            if (d < 0.0f) d = -d;
            if (d > tolerance) {
                prefix[idx] = 0;
                continue;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            int left = (c > 0) ? prefix[idx - 1] : 0;
            int up = (r > 0) ? prefix[idx - cols] : 0;
            int diag = (r > 0 && c > 0) ? prefix[idx - cols - 1] : 0;
            prefix[idx] = prefix[idx] + left + up - diag;
        }
    }

    return prefix[rows * cols - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stable_region_prefix(const float *grid, int rows, int cols, float tolerance, int *prefix)
{
    if (!grid || !prefix || rows <= 0 || cols <= 0) {
        return 0;
    }

    const size_t total = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix + i), vzero, vl);
        i += vl;
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                const float *p_center = grid + base + c;
                vfloat32m1_t v_center = __riscv_vle32_v_f32m1(p_center, vl);
                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(p_center - 1, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(p_center + 1, vl);
                vfloat32m1_t v_up = __riscv_vle32_v_f32m1(p_center - cols, vl);
                vfloat32m1_t v_down = __riscv_vle32_v_f32m1(p_center + cols, vl);

                vfloat32m1_t v_dl = __riscv_vfabs_v_f32m1(__riscv_vfsub_vv_f32m1(v_center, v_left, vl), vl);
                vfloat32m1_t v_dr = __riscv_vfabs_v_f32m1(__riscv_vfsub_vv_f32m1(v_center, v_right, vl), vl);
                vfloat32m1_t v_du = __riscv_vfabs_v_f32m1(__riscv_vfsub_vv_f32m1(v_center, v_up, vl), vl);
                vfloat32m1_t v_dd = __riscv_vfabs_v_f32m1(__riscv_vfsub_vv_f32m1(v_center, v_down, vl), vl);

                vint32m1_t vout = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m_bad = __riscv_vmfgt_vf_f32m1_b32(v_dl, tolerance, vl);
                vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_bad, vl);
                m_bad = __riscv_vmfgt_vf_f32m1_b32(v_dr, tolerance, vl);
                vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_bad, vl);
                m_bad = __riscv_vmfgt_vf_f32m1_b32(v_du, tolerance, vl);
                vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_bad, vl);
                m_bad = __riscv_vmfgt_vf_f32m1_b32(v_dd, tolerance, vl);
                vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_bad, vl);

                __riscv_vse32_v_i32m1((int32_t *)(prefix + base + c), vout, vl);
                c += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int row_acc = 0;
        if (r == 0) {
            for (int c = 0; c < cols; ++c) {
                row_acc += prefix[base + c];
                prefix[base + c] = row_acc;
            }
        } else {
            int prev_base = (r - 1) * cols;
            for (int c = 0; c < cols; ++c) {
                row_acc += prefix[base + c];
                prefix[base + c] = row_acc + prefix[prev_base + c];
            }
        }
    }

    return prefix[(int)(total - 1)];
}
