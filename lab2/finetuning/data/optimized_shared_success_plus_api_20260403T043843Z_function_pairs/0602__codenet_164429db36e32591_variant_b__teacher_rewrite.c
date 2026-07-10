/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0602
 * Dataset record id: teacher::codenet_164429db36e32591_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_164429db36e32591_variant_b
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
void smooth_matrix_until_stable(const float *input, float *output, float *workspace, int rows, int cols, int max_passes, float epsilon)
{
    int r, c, pass;
    int total = rows * cols;
    int changed = 1;
    float *current = output;
    float *next = workspace;

    for (r = 0; r < total; ++r) {
        current[r] = input[r];
    }

    if (rows <= 2 || cols <= 2 || max_passes <= 0) {
        return;
    }

    for (pass = 0; pass < max_passes && changed; ++pass) {
        changed = 0;

        for (c = 0; c < cols; ++c) {
            next[c] = current[c];
            next[(rows - 1) * cols + c] = current[(rows - 1) * cols + c];
        }

        for (r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            next[base] = current[base];
            next[base + cols - 1] = current[base + cols - 1];
        }

        for (r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            for (c = 1; c < cols - 1; ++c) {
                int idx = base + c;
                float center = current[idx];
                float neighbor_avg = (current[idx - 1] + current[idx + 1] +
                                      current[idx - cols] + current[idx + cols]) * 0.25f;
                float updated = 0.6f * center + 0.4f * neighbor_avg;
                float diff = updated - center;

                if (diff < 0.0f) {
                    diff = -diff;
                }
                if (diff > epsilon) {
                    changed = 1;
                }

                next[idx] = updated;
            }
        }

        {
            float *tmp = current;
            current = next;
            next = tmp;
        }
    }

    if (current != output) {
        for (r = 0; r < total; ++r) {
            output[r] = current[r];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_until_stable(const float *input, float *output, float *workspace, int rows, int cols, int max_passes, float epsilon)
{
    int r, c, pass;
    int total = rows * cols;
    int changed = 1;
    float *current = output;
    float *next = workspace;

    {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(input + i, vl);
            __riscv_vse32_v_f32m1(current + i, v, vl);
            i += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2 || max_passes <= 0) {
        return;
    }

    for (pass = 0; pass < max_passes && changed; ++pass) {
        changed = 0;

        {
            int bottom = (rows - 1) * cols;
            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t vtop = __riscv_vle32_v_f32m1(current + c, vl);
                vfloat32m1_t vbot = __riscv_vle32_v_f32m1(current + bottom + c, vl);
                __riscv_vse32_v_f32m1(next + c, vtop, vl);
                __riscv_vse32_v_f32m1(next + bottom + c, vbot, vl);
                c += (int)vl;
            }
        }

        for (r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            next[base] = current[base];
            next[base + cols - 1] = current[base + cols - 1];
        }

        for (r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                int idx = base + c;

                vfloat32m1_t left = __riscv_vle32_v_f32m1(current + idx - 1, vl);
                vfloat32m1_t right = __riscv_vle32_v_f32m1(current + idx + 1, vl);
                vfloat32m1_t up = __riscv_vle32_v_f32m1(current + idx - cols, vl);
                vfloat32m1_t down = __riscv_vle32_v_f32m1(current + idx + cols, vl);
                vfloat32m1_t center = __riscv_vle32_v_f32m1(current + idx, vl);

                vfloat32m1_t lr = __riscv_vfadd_vv_f32m1(left, right, vl);
                vfloat32m1_t ud = __riscv_vfadd_vv_f32m1(up, down, vl);
                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(lr, ud, vl);
                vfloat32m1_t neighbor_avg = __riscv_vfmul_vf_f32m1(sum, 0.25f, vl);

                vfloat32m1_t updated = __riscv_vfmul_vf_f32m1(center, 0.6f, vl);
                updated = __riscv_vfmacc_vf_f32m1(updated, 0.4f, neighbor_avg, vl);

                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(updated, center, vl);
                vfloat32m1_t vabsdiff = __riscv_vfabs_v_f32m1(vdiff, vl);
                vbool32_t m_changed = __riscv_vmfgt_vf_f32m1_b32(vabsdiff, epsilon, vl);
                changed |= (__riscv_vcpop_m_b32(m_changed, vl) != 0);

                __riscv_vse32_v_f32m1(next + idx, updated, vl);

                c += (int)vl;
            }
        }

        {
            float *tmp = current;
            current = next;
            next = tmp;
        }
    }

    if (current != output) {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(current + i, vl);
            __riscv_vse32_v_f32m1(output + i, v, vl);
            i += (int)vl;
        }
    }
}
