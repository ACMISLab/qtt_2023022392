/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7032
 * Dataset record id: teacher::codenet_b1ac573f4791806b_variant_b::grounded_direct_v1
 * sample_id: codenet_b1ac573f4791806b_variant_b
 * split: val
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
void damped_bitstride_accumulate(int rows, int cols,
                                 const float input[rows][cols],
                                 float output[rows][cols],
                                 int anchor_r, int anchor_c, float bias)
{
    if (rows <= 0 || cols <= 0) return;
    if (anchor_r < 0) anchor_r = 0;
    if (anchor_c < 0) anchor_c = 0;
    if (anchor_r >= rows || anchor_c >= cols) return;

    int r = anchor_r;
    while (r < rows) {
        int c = anchor_c;
        int r_step = (r + 1) & (-(r + 1));
        if (r_step <= 0) r_step = 1;

        while (c < cols) {
            float sum = input[r][c] + bias;
            float weight = 1.0f;

            if (r > 0) {
                sum += 0.25f * input[r - 1][c];
                weight += 0.25f;
            }
            if (r + 1 < rows) {
                sum += 0.25f * input[r + 1][c];
                weight += 0.25f;
            }
            if (c > 0) {
                sum += 0.25f * input[r][c - 1];
                weight += 0.25f;
            }
            if (c + 1 < cols) {
                sum += 0.25f * input[r][c + 1];
                weight += 0.25f;
            }

            output[r][c] = sum / weight;

            int c_step = (c + 1) & (-(c + 1));
            if (c_step <= 0) c_step = 1;
            c += c_step;
        }

        r += r_step;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void damped_bitstride_accumulate(int rows, int cols, const float input[rows][cols], float output[rows][cols], int anchor_r, int anchor_c, float bias)
{
    if (rows <= 0 || cols <= 0) return;
    if (anchor_r < 0) anchor_r = 0;
    if (anchor_c < 0) anchor_c = 0;
    if (anchor_r >= rows || anchor_c >= cols) return;

    int r = anchor_r;
    while (r < rows) {
        float temp_row[cols];
        const float *row_ptr = input[r];
        const int has_up = (r > 0);
        const int has_down = (r + 1 < rows);
        const float *up_row = has_up ? input[r - 1] : (const float *)0;
        const float *down_row = has_down ? input[r + 1] : (const float *)0;

        if (cols == 1) {
            float sum = row_ptr[0] + bias;
            float weight = 1.0f;
            if (has_up) {
                sum += 0.25f * up_row[0];
                weight += 0.25f;
            }
            if (has_down) {
                sum += 0.25f * down_row[0];
                weight += 0.25f;
            }
            temp_row[0] = sum / weight;
        } else {
            {
                float sum = row_ptr[0] + bias;
                float weight = 1.0f;
                if (has_up) {
                    sum += 0.25f * up_row[0];
                    weight += 0.25f;
                }
                if (has_down) {
                    sum += 0.25f * down_row[0];
                    weight += 0.25f;
                }
                sum += 0.25f * row_ptr[1];
                weight += 0.25f;
                temp_row[0] = sum / weight;
            }

            if (cols > 2) {
                int c = 1;
                float weight_interior = 1.0f + (has_up ? 0.25f : 0.0f) + (has_down ? 0.25f : 0.0f) + 0.5f;
                float inv_weight_interior = 1.0f / weight_interior;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                    vfloat32m1_t center = __riscv_vle32_v_f32m1(&row_ptr[c], vl);
                    vfloat32m1_t left = __riscv_vle32_v_f32m1(&row_ptr[c - 1], vl);
                    vfloat32m1_t right = __riscv_vle32_v_f32m1(&row_ptr[c + 1], vl);

                    vfloat32m1_t sumv = __riscv_vfadd_vf_f32m1(center, bias, vl);
                    if (has_up) {
                        vfloat32m1_t up = __riscv_vle32_v_f32m1(&up_row[c], vl);
                        sumv = __riscv_vfmacc_vf_f32m1(sumv, 0.25f, up, vl);
                    }
                    if (has_down) {
                        vfloat32m1_t down = __riscv_vle32_v_f32m1(&down_row[c], vl);
                        sumv = __riscv_vfmacc_vf_f32m1(sumv, 0.25f, down, vl);
                    }
                    sumv = __riscv_vfmacc_vf_f32m1(sumv, 0.25f, left, vl);
                    sumv = __riscv_vfmacc_vf_f32m1(sumv, 0.25f, right, vl);
                    vfloat32m1_t outv = __riscv_vfmul_vf_f32m1(sumv, inv_weight_interior, vl);
                    __riscv_vse32_v_f32m1(&temp_row[c], outv, vl);

                    c += (int)vl;
                }
            }

            {
                int c = cols - 1;
                float sum = row_ptr[c] + bias;
                float weight = 1.0f;
                if (has_up) {
                    sum += 0.25f * up_row[c];
                    weight += 0.25f;
                }
                if (has_down) {
                    sum += 0.25f * down_row[c];
                    weight += 0.25f;
                }
                sum += 0.25f * row_ptr[c - 1];
                weight += 0.25f;
                temp_row[c] = sum / weight;
            }
        }

        int c = anchor_c;
        while (c < cols) {
            output[r][c] = temp_row[c];
            int c_step = (c + 1) & (-(c + 1));
            if (c_step <= 0) c_step = 1;
            c += c_step;
        }

        int r_step = (r + 1) & (-(r + 1));
        if (r_step <= 0) r_step = 1;
        r += r_step;
    }
}
