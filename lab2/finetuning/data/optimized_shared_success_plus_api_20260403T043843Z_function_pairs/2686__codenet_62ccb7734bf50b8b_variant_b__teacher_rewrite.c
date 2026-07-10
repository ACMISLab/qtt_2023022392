/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2686
 * Dataset record id: teacher::codenet_62ccb7734bf50b8b_variant_b::grounded_direct_v1
 * sample_id: codenet_62ccb7734bf50b8b_variant_b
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
void block_relaxation_filter(const float *input, float *output, float *workspace, int rows, int cols, int dd, int block_size)
{
    int i, iter, br, bc, r, c;
    int total;
    int b;

    if (input == 0 || output == 0 || workspace == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    total = rows * cols;
    for (i = 0; i < total; ++i) {
        output[i] = input[i];
    }

    b = block_size > 0 ? block_size : 16;

    if (dd > 1) {
        for (iter = 0; iter < dd - 1; ++iter) {
            for (i = 0; i < total; ++i) {
                workspace[i] = output[i];
            }

            if (rows > 2 && cols > 2) {
                for (br = 1; br < rows - 1; br += b) {
                    int r_end = br + b;
                    if (r_end > rows - 1) {
                        r_end = rows - 1;
                    }

                    for (bc = 1; bc < cols - 1; bc += b) {
                        int c_end = bc + b;
                        if (c_end > cols - 1) {
                            c_end = cols - 1;
                        }

                        for (r = br; r < r_end; ++r) {
                            int row = r * cols;
                            for (c = bc; c < c_end; ++c) {
                                int idx = row + c;
                                float cross = output[idx - 1] + output[idx + 1]
                                            + output[idx - cols] + output[idx + cols];
                                float diag = output[idx - cols - 1] + output[idx - cols + 1]
                                           + output[idx + cols - 1] + output[idx + cols + 1];
                                workspace[idx] = output[idx] * 0.42f
                                               + cross * 0.115f
                                               + diag * 0.03f
                                               + 0.0002f * (float)(iter + 1);
                            }
                        }
                    }
                }
            }

            for (i = 0; i < total; ++i) {
                output[i] = workspace[i];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_relaxation_filter(const float *input, float *output, float *workspace, int rows, int cols, int dd, int block_size)
{
    int i, iter, br, bc, r, c;
    int total;
    int b;

    if (input == 0 || output == 0 || workspace == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    total = rows * cols;
    i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(input + i, vl);
        __riscv_vse32_v_f32m1(output + i, vin, vl);
        i += (int)vl;
    }

    b = block_size > 0 ? block_size : 16;

    if (dd > 1) {
        for (iter = 0; iter < dd - 1; ++iter) {
            float iter_bias = 0.0002f * (float)(iter + 1);
            i = 0;
            while (i < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
                vfloat32m1_t vout = __riscv_vle32_v_f32m1(output + i, vl);
                __riscv_vse32_v_f32m1(workspace + i, vout, vl);
                i += (int)vl;
            }

            if (rows > 2 && cols > 2) {
                for (br = 1; br < rows - 1; br += b) {
                    int r_end = br + b;
                    if (r_end > rows - 1) {
                        r_end = rows - 1;
                    }

                    for (bc = 1; bc < cols - 1; bc += b) {
                        int c_end = bc + b;
                        if (c_end > cols - 1) {
                            c_end = cols - 1;
                        }

                        for (r = br; r < r_end; ++r) {
                            int row = r * cols;
                            c = bc;
                            while (c < c_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                                int idx = row + c;
                                const float *p = output + idx;

                                vfloat32m1_t center = __riscv_vle32_v_f32m1(p, vl);
                                vfloat32m1_t left = __riscv_vle32_v_f32m1(p - 1, vl);
                                vfloat32m1_t right = __riscv_vle32_v_f32m1(p + 1, vl);
                                vfloat32m1_t up = __riscv_vle32_v_f32m1(p - cols, vl);
                                vfloat32m1_t down = __riscv_vle32_v_f32m1(p + cols, vl);

                                vfloat32m1_t up_left = __riscv_vle32_v_f32m1(p - cols - 1, vl);
                                vfloat32m1_t up_right = __riscv_vle32_v_f32m1(p - cols + 1, vl);
                                vfloat32m1_t down_left = __riscv_vle32_v_f32m1(p + cols - 1, vl);
                                vfloat32m1_t down_right = __riscv_vle32_v_f32m1(p + cols + 1, vl);

                                vfloat32m1_t cross = __riscv_vfadd_vv_f32m1(left, right, vl);
                                cross = __riscv_vfadd_vv_f32m1(cross, up, vl);
                                cross = __riscv_vfadd_vv_f32m1(cross, down, vl);

                                vfloat32m1_t diag = __riscv_vfadd_vv_f32m1(up_left, up_right, vl);
                                diag = __riscv_vfadd_vv_f32m1(diag, down_left, vl);
                                diag = __riscv_vfadd_vv_f32m1(diag, down_right, vl);

                                vfloat32m1_t result = __riscv_vfmul_vf_f32m1(center, 0.42f, vl);
                                result = __riscv_vfmacc_vf_f32m1(result, 0.115f, cross, vl);
                                result = __riscv_vfmacc_vf_f32m1(result, 0.03f, diag, vl);
                                result = __riscv_vfadd_vf_f32m1(result, iter_bias, vl);

                                __riscv_vse32_v_f32m1(workspace + idx, result, vl);
                                c += (int)vl;
                            }
                        }
                    }
                }
            }

            i = 0;
            while (i < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
                vfloat32m1_t vws = __riscv_vle32_v_f32m1(workspace + i, vl);
                __riscv_vse32_v_f32m1(output + i, vws, vl);
                i += (int)vl;
            }
        }
    }
}
