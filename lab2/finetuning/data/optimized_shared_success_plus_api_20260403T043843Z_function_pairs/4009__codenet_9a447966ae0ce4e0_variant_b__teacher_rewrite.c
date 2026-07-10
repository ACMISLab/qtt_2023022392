/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4009
 * Dataset record id: teacher::codenet_9a447966ae0ce4e0_variant_b::grounded_direct_v1
 * sample_id: codenet_9a447966ae0ce4e0_variant_b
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
void box_blur3x3_scalar(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_base = rr * cols;

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[row_base + cc];
                    ++count;
                }
            }

            dst[r * cols + c] = sum / (float)count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void box_blur3x3_scalar(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                float sum = 0.0f;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[row_base + cc];
                        ++count;
                    }
                }
                dst[r * cols + c] = sum / (float)count;
            }
        }
        return;
    }

    {
        const float *row0 = src;
        const float *row1 = src + cols;

        {
            float sum = 0.0f;
            sum += row0[0];
            sum += row0[1];
            sum += row1[0];
            sum += row1[1];
            dst[0] = sum / 4.0f;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(row0 + c - 1, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0 + c, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0 + c + 1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row1 + c - 1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row1 + c, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row1 + c + 1, vl), vl);
            vsum = __riscv_vfdiv_vf_f32m1(vsum, 6.0f, vl);
            __riscv_vse32_v_f32m1(dst + c, vsum, vl);
            c += (int)vl;
        }

        {
            float sum = 0.0f;
            sum += row0[cols - 2];
            sum += row0[cols - 1];
            sum += row1[cols - 2];
            sum += row1[cols - 1];
            dst[cols - 1] = sum / 4.0f;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            float sum = 0.0f;
            const float *rowm1 = src + (r - 1) * cols;
            const float *row0 = rowm1 + cols;
            const float *rowp1 = row0 + cols;
            sum += rowm1[0];
            sum += rowm1[1];
            sum += row0[0];
            sum += row0[1];
            sum += rowp1[0];
            sum += rowp1[1];
            dst[r * cols] = sum / 6.0f;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const float *rowm1 = src + (r - 1) * cols + c;
            const float *row0 = src + r * cols + c;
            const float *rowp1 = src + (r + 1) * cols + c;

            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(rowm1 - 1, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(rowm1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(rowm1 + 1, vl), vl);

            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0 - 1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0 + 1, vl), vl);

            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(rowp1 - 1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(rowp1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(rowp1 + 1, vl), vl);

            vsum = __riscv_vfdiv_vf_f32m1(vsum, 9.0f, vl);
            __riscv_vse32_v_f32m1(dst + r * cols + c, vsum, vl);

            c += (int)vl;
        }

        {
            float sum = 0.0f;
            const float *rowm1 = src + (r - 1) * cols;
            const float *row0 = rowm1 + cols;
            const float *rowp1 = row0 + cols;
            sum += rowm1[cols - 2];
            sum += rowm1[cols - 1];
            sum += row0[cols - 2];
            sum += row0[cols - 1];
            sum += rowp1[cols - 2];
            sum += rowp1[cols - 1];
            dst[r * cols + (cols - 1)] = sum / 6.0f;
        }
    }

    {
        const float *rowm1 = src + (rows - 2) * cols;
        const float *row0 = rowm1 + cols;
        float *out = dst + (rows - 1) * cols;

        {
            float sum = 0.0f;
            sum += rowm1[0];
            sum += rowm1[1];
            sum += row0[0];
            sum += row0[1];
            out[0] = sum / 4.0f;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(rowm1 + c - 1, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(rowm1 + c, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(rowm1 + c + 1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0 + c - 1, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0 + c, vl), vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, __riscv_vle32_v_f32m1(row0 + c + 1, vl), vl);
            vsum = __riscv_vfdiv_vf_f32m1(vsum, 6.0f, vl);
            __riscv_vse32_v_f32m1(out + c, vsum, vl);
            c += (int)vl;
        }

        {
            float sum = 0.0f;
            sum += rowm1[cols - 2];
            sum += rowm1[cols - 1];
            sum += row0[cols - 2];
            sum += row0[cols - 1];
            out[cols - 1] = sum / 4.0f;
        }
    }
}
