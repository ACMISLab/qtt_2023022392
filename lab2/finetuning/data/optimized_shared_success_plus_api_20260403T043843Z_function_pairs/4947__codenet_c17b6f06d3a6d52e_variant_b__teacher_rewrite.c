/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4947
 * Dataset record id: teacher::codenet_c17b6f06d3a6d52e_variant_b::grounded_direct_v1
 * sample_id: codenet_c17b6f06d3a6d52e_variant_b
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
void smooth_matrix_steps(const float *input, float *output, float *workspace, int rows, int cols, int n) {
    if (!input || !output || !workspace || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        workspace[i] = input[i];
    }

    if (n <= 0 || rows < 3 || cols < 3) {
        for (int i = 0; i < total; ++i) {
            output[i] = workspace[i];
        }
        return;
    }

    for (int step = 1; step <= n; ++step) {
        float k = 1.0f / (float)(step + 1);

        const float *top_src = workspace;
        const float *bottom_src = workspace + (rows - 1) * cols;
        float *top_dst = output;
        float *bottom_dst = output + (rows - 1) * cols;

        for (int c = 0; c < cols; ++c) {
            top_dst[c] = top_src[c];
            bottom_dst[c] = bottom_src[c];
        }

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            output[base] = workspace[base];
            output[base + cols - 1] = workspace[base + cols - 1];

            for (int c = 1; c < cols - 1; ++c) {
                int idx = base + c;
                float center = workspace[idx];
                float neighbor_sum =
                    workspace[idx - cols] +
                    workspace[idx + cols] +
                    workspace[idx - 1] +
                    workspace[idx + 1];

                output[idx] = center + k * (neighbor_sum - 4.0f * center);
            }
        }

        if (step < n) {
            for (int i = 0; i < total; ++i) {
                workspace[i] = output[i];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_steps(const float *input, float *output, float *workspace, int rows, int cols, int n)
{
    if (!input || !output || !workspace || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(input + i, vl);
        __riscv_vse32_v_f32m1(workspace + i, v, vl);
        i += (int)vl;
    }

    if (n <= 0 || rows < 3 || cols < 3) {
        for (int i = 0; i < total;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(workspace + i, vl);
            __riscv_vse32_v_f32m1(output + i, v, vl);
            i += (int)vl;
        }
        return;
    }

    for (int step = 1; step <= n; ++step) {
        float k = 1.0f / (float)(step + 1);

        const float *top_src = workspace;
        const float *bottom_src = workspace + (rows - 1) * cols;
        float *top_dst = output;
        float *bottom_dst = output + (rows - 1) * cols;

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vt = __riscv_vle32_v_f32m1(top_src + c, vl);
            vfloat32m1_t vb = __riscv_vle32_v_f32m1(bottom_src + c, vl);
            __riscv_vse32_v_f32m1(top_dst + c, vt, vl);
            __riscv_vse32_v_f32m1(bottom_dst + c, vb, vl);
            c += (int)vl;
        }

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            const float *row = workspace + base;
            const float *row_top = row - cols;
            const float *row_bottom = row + cols;
            float *out_row = output + base;

            out_row[0] = row[0];
            out_row[cols - 1] = row[cols - 1];

            int c = 1;
            while (c < cols - 1) {
                int rem = (cols - 1) - c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                const float *p_center = row + c;
                const float *p_top = row_top + c;
                const float *p_bottom = row_bottom + c;
                const float *p_left = p_center - 1;
                const float *p_right = p_center + 1;

                vfloat32m1_t v_center = __riscv_vle32_v_f32m1(p_center, vl);
                vfloat32m1_t v_top = __riscv_vle32_v_f32m1(p_top, vl);
                vfloat32m1_t v_bottom = __riscv_vle32_v_f32m1(p_bottom, vl);
                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(p_left, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(p_right, vl);

                vfloat32m1_t v_sum = __riscv_vfadd_vv_f32m1(v_top, v_bottom, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                vfloat32m1_t v_neg4c = __riscv_vfmul_vf_f32m1(v_center, -4.0f, vl);
                vfloat32m1_t v_diff = __riscv_vfadd_vv_f32m1(v_sum, v_neg4c, vl);
                vfloat32m1_t v_out = __riscv_vfmacc_vf_f32m1(v_center, k, v_diff, vl);

                __riscv_vse32_v_f32m1(out_row + c, v_out, vl);
                c += (int)vl;
            }
        }

        if (step < n) {
            for (int i = 0; i < total;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(output + i, vl);
                __riscv_vse32_v_f32m1(workspace + i, v, vl);
                i += (int)vl;
            }
        }
    }
}
