/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1915
 * Dataset record id: teacher::codenet_44a45b3a526f73d8_variant_b::grounded_direct_v1
 * sample_id: codenet_44a45b3a526f73d8_variant_b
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
void block_weighted_smooth_2d(const float *src, float *dst, int rows, int cols, int block_size)
{
    int r, c, br, bc;

    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    for (r = 0; r < rows * cols; ++r) {
        dst[r] = src[r];
    }

    br = 1;
    while (br < rows - 1) {
        int r_stop = br + block_size;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        bc = 1;
        while (bc < cols - 1) {
            int c_stop = bc + block_size;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            for (r = br; r < r_stop; ++r) {
                const float *row_prev = src + (r - 1) * cols;
                const float *row_cur = src + r * cols;
                const float *row_next = src + (r + 1) * cols;
                float *row_out = dst + r * cols;

                for (c = bc; c < c_stop; ++c) {
                    float sum = 0.0f;
                    sum += row_prev[c - 1] + 2.0f * row_prev[c] + row_prev[c + 1];
                    sum += 2.0f * row_cur[c - 1] + 4.0f * row_cur[c] + 2.0f * row_cur[c + 1];
                    sum += row_next[c - 1] + 2.0f * row_next[c] + row_next[c + 1];
                    row_out[c] = sum * 0.0625f;
                }
            }

            bc = c_stop;
        }

        br = r_stop;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_weighted_smooth_2d(const float *src, float *dst, int rows, int cols, int block_size)
{
    int r, c, br, bc;

    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    {
        int n = rows * cols;
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(n - i));
            vfloat32m2_t v = __riscv_vle32_v_f32m2(src + i, vl);
            __riscv_vse32_v_f32m2(dst + i, v, vl);
            i += (int)vl;
        }
    }

    br = 1;
    while (br < rows - 1) {
        int r_stop = br + block_size;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        bc = 1;
        while (bc < cols - 1) {
            int c_stop = bc + block_size;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            for (r = br; r < r_stop; ++r) {
                const float *row_prev = src + (r - 1) * cols;
                const float *row_cur = src + r * cols;
                const float *row_next = src + (r + 1) * cols;
                float *row_out = dst + r * cols;

                c = bc;
                while (c < c_stop) {
                    size_t vl = __riscv_vsetvl_e32m2((size_t)(c_stop - c));

                    vfloat32m2_t prev_l = __riscv_vle32_v_f32m2(row_prev + c - 1, vl);
                    vfloat32m2_t prev_c = __riscv_vle32_v_f32m2(row_prev + c, vl);
                    vfloat32m2_t prev_r = __riscv_vle32_v_f32m2(row_prev + c + 1, vl);

                    vfloat32m2_t cur_l = __riscv_vle32_v_f32m2(row_cur + c - 1, vl);
                    vfloat32m2_t cur_c = __riscv_vle32_v_f32m2(row_cur + c, vl);
                    vfloat32m2_t cur_r = __riscv_vle32_v_f32m2(row_cur + c + 1, vl);

                    vfloat32m2_t next_l = __riscv_vle32_v_f32m2(row_next + c - 1, vl);
                    vfloat32m2_t next_c = __riscv_vle32_v_f32m2(row_next + c, vl);
                    vfloat32m2_t next_r = __riscv_vle32_v_f32m2(row_next + c + 1, vl);

                    vfloat32m2_t sum = prev_l;
                    sum = __riscv_vfadd_vv_f32m2(sum, prev_r, vl);
                    sum = __riscv_vfmacc_vf_f32m2(sum, 2.0f, prev_c, vl);

                    sum = __riscv_vfmacc_vf_f32m2(sum, 2.0f, cur_l, vl);
                    sum = __riscv_vfmacc_vf_f32m2(sum, 4.0f, cur_c, vl);
                    sum = __riscv_vfmacc_vf_f32m2(sum, 2.0f, cur_r, vl);

                    sum = __riscv_vfadd_vv_f32m2(sum, next_l, vl);
                    sum = __riscv_vfadd_vv_f32m2(sum, next_r, vl);
                    sum = __riscv_vfmacc_vf_f32m2(sum, 2.0f, next_c, vl);

                    sum = __riscv_vfmul_vf_f32m2(sum, 0.0625f, vl);
                    __riscv_vse32_v_f32m2(row_out + c, sum, vl);

                    c += (int)vl;
                }
            }

            bc = c_stop;
        }

        br = r_stop;
    }
}
