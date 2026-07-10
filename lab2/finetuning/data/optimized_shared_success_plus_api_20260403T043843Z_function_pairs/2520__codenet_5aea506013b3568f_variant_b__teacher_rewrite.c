/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2520
 * Dataset record id: teacher::codenet_5aea506013b3568f_variant_b::grounded_direct_v1
 * sample_id: codenet_5aea506013b3568f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void tiled_cross_blur(const float *input, float *output, int rows, int cols, int stride, int tile) {
    if (!input || !output || rows <= 0 || cols <= 0 || stride < cols || tile <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * stride + c;
                    float center = input[idx];
                    float neighbor_sum = 0.0f;
                    int neighbor_count = 0;

                    if (r > 0) {
                        neighbor_sum += input[(r - 1) * stride + c];
                        neighbor_count++;
                    }
                    if (r + 1 < rows) {
                        neighbor_sum += input[(r + 1) * stride + c];
                        neighbor_count++;
                    }
                    if (c > 0) {
                        neighbor_sum += input[r * stride + (c - 1)];
                        neighbor_count++;
                    }
                    if (c + 1 < cols) {
                        neighbor_sum += input[r * stride + (c + 1)];
                        neighbor_count++;
                    }

                    if (neighbor_count > 0) {
                        output[idx] = 0.55f * center + 0.45f * (neighbor_sum / (float)neighbor_count);
                    } else {
                        output[idx] = center;
                    }

                    c++;
                }
                r++;
            }

            bc += tile;
        }

        br += tile;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_cross_blur(const float *input, float *output, int rows, int cols, int stride, int tile)
{
    if (!input || !output || rows <= 0 || cols <= 0 || stride < cols || tile <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                const float *in_row = input + r * stride;
                float *out_row = output + r * stride;

                if (r > 0 && r + 1 < rows) {
                    const float *up_row = in_row - stride;
                    const float *down_row = in_row + stride;
                    int vec_start = bc < 1 ? 1 : bc;
                    int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    int c = bc;
                    while (c < vec_start) {
                        float center = in_row[c];
                        float neighbor_sum = up_row[c] + down_row[c];
                        int neighbor_count = 2;
                        if (c > 0) {
                            neighbor_sum += in_row[c - 1];
                            neighbor_count++;
                        }
                        if (c + 1 < cols) {
                            neighbor_sum += in_row[c + 1];
                            neighbor_count++;
                        }

                        out_row[c] = 0.55f * center + 0.45f * (neighbor_sum / (float)neighbor_count);
                        c++;
                    }

                    c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                        vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(in_row + c, vl);
                        vfloat32m1_t vup = __riscv_vle32_v_f32m1(in_row - stride + c, vl);
                        vfloat32m1_t vdown = __riscv_vle32_v_f32m1(in_row + stride + c, vl);
                        vfloat32m1_t vleft = __riscv_vle32_v_f32m1(in_row + c - 1, vl);
                        vfloat32m1_t vright = __riscv_vle32_v_f32m1(in_row + c + 1, vl);

                        vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vup, vdown, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, vleft, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);

                        vfloat32m1_t vmain = __riscv_vfmul_vf_f32m1(vcenter, 0.55f, vl);
                        vfloat32m1_t vnbr = __riscv_vfmul_vf_f32m1(vsum, 0.1125f, vl);
                        vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vmain, vnbr, vl);

                        __riscv_vse32_v_f32m1(out_row + c, vout, vl);
                        c += (int)vl;
                    }

                    while (c < c_end) {
                        float center = in_row[c];
                        float neighbor_sum = up_row[c] + down_row[c];
                        int neighbor_count = 2;
                        if (c > 0) {
                            neighbor_sum += in_row[c - 1];
                            neighbor_count++;
                        }
                        if (c + 1 < cols) {
                            neighbor_sum += in_row[c + 1];
                            neighbor_count++;
                        }

                        out_row[c] = 0.55f * center + 0.45f * (neighbor_sum / (float)neighbor_count);
                        c++;
                    }
                } else {
                    const float *up_row = (r > 0) ? (in_row - stride) : 0;
                    const float *down_row = (r + 1 < rows) ? (in_row + stride) : 0;
                    int c = bc;
                    while (c < c_end) {
                        float center = in_row[c];
                        float neighbor_sum = 0.0f;
                        int neighbor_count = 0;

                        if (up_row) {
                            neighbor_sum += up_row[c];
                            neighbor_count++;
                        }
                        if (down_row) {
                            neighbor_sum += down_row[c];
                            neighbor_count++;
                        }
                        if (c > 0) {
                            neighbor_sum += in_row[c - 1];
                            neighbor_count++;
                        }
                        if (c + 1 < cols) {
                            neighbor_sum += in_row[c + 1];
                            neighbor_count++;
                        }

                        if (neighbor_count > 0) {
                            out_row[c] = 0.55f * center + 0.45f * (neighbor_sum / (float)neighbor_count);
                        } else {
                            out_row[c] = center;
                        }
                        c++;
                    }
                }

                r++;
            }

            bc += tile;
        }

        br += tile;
    }
}
