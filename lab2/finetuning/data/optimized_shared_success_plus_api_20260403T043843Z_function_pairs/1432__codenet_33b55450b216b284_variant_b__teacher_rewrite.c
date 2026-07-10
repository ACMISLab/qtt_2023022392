/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1432
 * Dataset record id: teacher::codenet_33b55450b216b284_variant_b::grounded_direct_v1
 * sample_id: codenet_33b55450b216b284_variant_b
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
int smooth_block_matrix(const float *input, float *output, int rows, int cols,
                        const int *B, int lb, const int *C, int lc, int qiu) {
    if (!input || !output || !B || !C || rows <= 0 || cols <= 0 || lb <= 0 || lc <= 0) {
        return -1;
    }

    int b_increasing = 1;
    for (int i = 1; i < lb; ++i) {
        if (B[i - 1] >= B[i]) {
            b_increasing = 0;
            break;
        }
    }

    int c_increasing = 1;
    for (int i = 1; i < lc; ++i) {
        if (C[i - 1] >= C[i]) {
            c_increasing = 0;
            break;
        }
    }

    if (qiu <= 10 || !b_increasing || !c_increasing) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                output[r * cols + c] = input[r * cols + c];
            }
        }
        return 0;
    }

    int block_r = 0;
    for (int r = 0; r < rows; ++r) {
        while (block_r + 1 < lb && r >= B[block_r + 1]) {
            ++block_r;
        }

        int block_c = 0;
        for (int c = 0; c < cols; ++c) {
            while (block_c + 1 < lc && c >= C[block_c + 1]) {
                ++block_c;
            }

            float neighborhood_sum = 0.0f;
            int samples = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const float *row_ptr = input + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    neighborhood_sum += row_ptr[cc];
                    ++samples;
                }
            }

            int weight = 1 + ((block_r + block_c) & 1);
            output[r * cols + c] = (neighborhood_sum / (float)samples) * (float)weight;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_block_matrix(const float *input, float *output, int rows, int cols, const int *B, int lb, const int *C, int lc, int qiu)
{
    if (!input || !output || !B || !C || rows <= 0 || cols <= 0 || lb <= 0 || lc <= 0) {
        return -1;
    }

    int b_increasing = 1;
    for (int i = 1; i < lb; ++i) {
        if (B[i - 1] >= B[i]) {
            b_increasing = 0;
            break;
        }
    }

    int c_increasing = 1;
    for (int i = 1; i < lc; ++i) {
        if (C[i - 1] >= C[i]) {
            c_increasing = 0;
            break;
        }
    }

    if (qiu <= 10 || !b_increasing || !c_increasing) {
        for (int r = 0; r < rows; ++r) {
            const float *src = input + (ptrdiff_t)r * cols;
            float *dst = output + (ptrdiff_t)r * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
                vfloat32m8_t v = __riscv_vle32_v_f32m8(src + c, vl);
                __riscv_vse32_v_f32m8(dst + c, v, vl);
                c += (int)vl;
            }
        }
        return 0;
    }

    int block_r = 0;
    for (int r = 0; r < rows; ++r) {
        while (block_r + 1 < lb && r >= B[block_r + 1]) {
            ++block_r;
        }

        float *outrow = output + (ptrdiff_t)r * cols;

        if (r == 0 || r == rows - 1 || cols < 3 || rows < 3) {
            int block_c = 0;
            for (int c = 0; c < cols; ++c) {
                while (block_c + 1 < lc && c >= C[block_c + 1]) {
                    ++block_c;
                }

                float neighborhood_sum = 0.0f;
                int samples = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const float *row_ptr = input + (ptrdiff_t)rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        neighborhood_sum += row_ptr[cc];
                        ++samples;
                    }
                }

                int weight = 1 + ((block_r + block_c) & 1);
                outrow[c] = (neighborhood_sum / (float)samples) * (float)weight;
            }
            continue;
        }

        const float *row0 = input + (ptrdiff_t)r * cols;
        const float *rowm1 = row0 - cols;
        const float *rowp1 = row0 + cols;

        int block_c0 = 0;
        while (block_c0 + 1 < lc && 0 >= C[block_c0 + 1]) {
            ++block_c0;
        }
        {
            const int weight = 1 + ((block_r + block_c0) & 1);
            const float sum = rowm1[0] + rowm1[1] + row0[0] + row0[1] + rowp1[0] + rowp1[1];
            outrow[0] = sum * ((float)weight * (1.0f / 6.0f));
        }

        if (cols > 2) {
            int c = 1;
            int block_c = 0;
            while (block_c + 1 < lc && c >= C[block_c + 1]) {
                ++block_c;
            }

            while (c <= cols - 2) {
                while (block_c + 1 < lc && c >= C[block_c + 1]) {
                    ++block_c;
                }

                int seg_end = cols - 2;
                if (block_c + 1 < lc) {
                    int boundary = C[block_c + 1];
                    int end_by_boundary = boundary - 1;
                    if (end_by_boundary < seg_end) {
                        seg_end = end_by_boundary;
                    }
                }

                if (seg_end >= c) {
                    int weight = 1 + ((block_r + block_c) & 1);
                    float factor = (float)weight * (1.0f / 9.0f);

                    int cc = c;
                    while (cc <= seg_end) {
                        int remaining = seg_end - cc + 1;
                        size_t vl = __riscv_vsetvl_e32m2((size_t)remaining);

                        const float *p0 = rowm1 + (cc - 1);
                        const float *p1 = row0 + (cc - 1);
                        const float *p2 = rowp1 + (cc - 1);

                        vfloat32m2_t sum = __riscv_vle32_v_f32m2(p0 + 0, vl);
                        vfloat32m2_t t = __riscv_vle32_v_f32m2(p0 + 1, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                        t = __riscv_vle32_v_f32m2(p0 + 2, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);

                        t = __riscv_vle32_v_f32m2(p1 + 0, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                        t = __riscv_vle32_v_f32m2(p1 + 1, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                        t = __riscv_vle32_v_f32m2(p1 + 2, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);

                        t = __riscv_vle32_v_f32m2(p2 + 0, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                        t = __riscv_vle32_v_f32m2(p2 + 1, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);
                        t = __riscv_vle32_v_f32m2(p2 + 2, vl);
                        sum = __riscv_vfadd_vv_f32m2(sum, t, vl);

                        vfloat32m2_t outv = __riscv_vfmul_vf_f32m2(sum, factor, vl);
                        __riscv_vse32_v_f32m2(outrow + cc, outv, vl);

                        cc += (int)vl;
                    }
                }

                c = seg_end + 1;
            }
        }

        {
            int c = cols - 1;
            int block_c = 0;
            while (block_c + 1 < lc && c >= C[block_c + 1]) {
                ++block_c;
            }

            const int weight = 1 + ((block_r + block_c) & 1);
            const float sum = rowm1[c - 1] + rowm1[c] + row0[c - 1] + row0[c] + rowp1[c - 1] + rowp1[c];
            outrow[c] = sum * ((float)weight * (1.0f / 6.0f));
        }
    }

    return 1;
}
