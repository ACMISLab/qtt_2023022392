/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1390
 * Dataset record id: teacher::codenet_31b0ab8137696ec0_variant_b::grounded_direct_v1
 * sample_id: codenet_31b0ab8137696ec0_variant_b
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
void smooth_and_prune_periodic(const float *input, float *output, unsigned char *mask, int rows, int cols)
{
    int r, c, dr, dc, rr, cc;
    if (input == 0 || output == 0 || mask == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int count = 0;
            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += input[nr * cols + nc];
                    ++count;
                }
            }
            output[r * cols + c] = sum / (float)count;
        }
    }

    for (r = 2; r < rows; ++r) {
        for (c = 2; c < cols; ++c) {
            int base = r * cols + c;
            if (mask[base]) {
                for (rr = r + r; rr < rows; rr += r) {
                    mask[rr * cols + c] = 0;
                }
                for (cc = c + c; cc < cols; cc += c) {
                    mask[r * cols + cc] = 0;
                }
                for (rr = r + r, cc = c + c; rr < rows && cc < cols; rr += r, cc += c) {
                    mask[rr * cols + cc] = 0;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_and_prune_periodic(const float *input, float *output, unsigned char *mask, int rows, int cols)
{
    int r, c, rr, cc;
    if (input == 0 || output == 0 || mask == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows >= 3 && cols >= 3) {
        /* Top row */
        {
            const float *row0 = input;
            const float *row1 = input + cols;
            float *out0 = output;

            float sum = row0[0] + row0[1] + row1[0] + row1[1];
            out0[0] = sum / 4.0f;

            c = 1;
            while (c < cols - 1) {
                int rem = (cols - 1) - c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                vfloat32m1_t sumv = __riscv_vle32_v_f32m1(row0 + (c - 1), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row0 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row0 + (c + 1), vl), vl);

                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row1 + (c - 1), vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row1 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row1 + (c + 1), vl), vl);

                vfloat32m1_t outv = __riscv_vfdiv_vf_f32m1(sumv, 6.0f, vl);
                __riscv_vse32_v_f32m1(out0 + c, outv, vl);

                c += (int)vl;
            }

            sum = row0[cols - 2] + row0[cols - 1] + row1[cols - 2] + row1[cols - 1];
            out0[cols - 1] = sum / 4.0f;
        }

        /* Middle rows */
        for (r = 1; r < rows - 1; ++r) {
            const float *rm1 = input + (r - 1) * cols;
            const float *r0  = input + r * cols;
            const float *rp1 = input + (r + 1) * cols;
            float *outrow = output + r * cols;

            float sum = rm1[0] + rm1[1] + r0[0] + r0[1] + rp1[0] + rp1[1];
            outrow[0] = sum / 6.0f;

            /* Interior (vector) */
            c = 1;
            while (c < cols - 1) {
                int rem = (cols - 1) - c; /* count of interior elements remaining */
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                vfloat32m1_t sumv = __riscv_vle32_v_f32m1(rm1 + (c - 1), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rm1 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rm1 + (c + 1), vl), vl);

                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(r0 + (c - 1), vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(r0 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(r0 + (c + 1), vl), vl);

                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rp1 + (c - 1), vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rp1 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rp1 + (c + 1), vl), vl);

                vfloat32m1_t outv = __riscv_vfdiv_vf_f32m1(sumv, 9.0f, vl);
                __riscv_vse32_v_f32m1(outrow + c, outv, vl);

                c += (int)vl;
            }

            sum = rm1[cols - 2] + rm1[cols - 1] + r0[cols - 2] + r0[cols - 1] + rp1[cols - 2] + rp1[cols - 1];
            outrow[cols - 1] = sum / 6.0f;
        }

        /* Bottom row */
        {
            const float *rowm1 = input + (rows - 2) * cols;
            const float *row0 = input + (rows - 1) * cols;
            float *out0 = output + (rows - 1) * cols;

            float sum = rowm1[0] + rowm1[1] + row0[0] + row0[1];
            out0[0] = sum / 4.0f;

            c = 1;
            while (c < cols - 1) {
                int rem = (cols - 1) - c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                vfloat32m1_t sumv = __riscv_vle32_v_f32m1(rowm1 + (c - 1), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rowm1 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rowm1 + (c + 1), vl), vl);

                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row0 + (c - 1), vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row0 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(row0 + (c + 1), vl), vl);

                vfloat32m1_t outv = __riscv_vfdiv_vf_f32m1(sumv, 6.0f, vl);
                __riscv_vse32_v_f32m1(out0 + c, outv, vl);

                c += (int)vl;
            }

            sum = rowm1[cols - 2] + rowm1[cols - 1] + row0[cols - 2] + row0[cols - 1];
            out0[cols - 1] = sum / 4.0f;
        }
    } else {
        int dr, dc;
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                float sum = 0.0f;
                int count = 0;
                for (dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    for (dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) continue;
                        sum += input[nr * cols + nc];
                        ++count;
                    }
                }
                output[r * cols + c] = sum / (float)count;
            }
        }
    }

    for (r = 2; r < rows; ++r) {
        for (c = 2; c < cols; ++c) {
            int base = r * cols + c;
            if (mask[base]) {
                for (rr = r + r; rr < rows; rr += r) {
                    mask[rr * cols + c] = 0;
                }
                for (cc = c + c; cc < cols; cc += c) {
                    mask[r * cols + cc] = 0;
                }
                for (rr = r + r, cc = c + c; rr < rows && cc < cols; rr += r, cc += c) {
                    mask[rr * cols + cc] = 0;
                }
            }
        }
    }
}
