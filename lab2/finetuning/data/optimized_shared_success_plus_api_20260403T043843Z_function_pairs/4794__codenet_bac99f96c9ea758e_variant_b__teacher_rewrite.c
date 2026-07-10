/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4794
 * Dataset record id: teacher::codenet_bac99f96c9ea758e_variant_b::grounded_direct_v1
 * sample_id: codenet_bac99f96c9ea758e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void compute_block_top2_sum(const float *src, int rows, int cols, int src_stride, int block_rows, int block_cols, float *dst) {
    int br, bc, r, c;
    int out_idx = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            float max1 = 0.0f;
            float max2 = 0.0f;
            int initialized = 0;

            for (r = br; r < r_end; ++r) {
                const float *row_ptr = src + r * src_stride;
                for (c = bc; c < c_end; ++c) {
                    float v = row_ptr[c];
                    if (!initialized) {
                        max1 = v;
                        max2 = v;
                        initialized = 1;
                    } else if (v >= max1) {
                        max2 = max1;
                        max1 = v;
                    } else if (v > max2) {
                        max2 = v;
                    }
                }
            }

            dst[out_idx++] = max1 + max2;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_block_top2_sum(const float *src, int rows, int cols, int src_stride, int block_rows, int block_cols, float *dst)
{
    int br, bc, r, c;
    int out_idx = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            float max1 = 0.0f;
            float max2 = 0.0f;

            int height = r_end - br;
            int width = c_end - bc;
            int elem_count = height * width;
            float first = src[(ptrdiff_t)br * (ptrdiff_t)src_stride + bc];

            if (elem_count == 1) {
                dst[out_idx++] = first + first;
                continue;
            }

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vfloat32m1_t vmax1 = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), vlmax);
            vfloat32m1_t vmax2 = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), vlmax);

            for (r = br; r < r_end; ++r) {
                const float *row_ptr = src + (ptrdiff_t)r * (ptrdiff_t)src_stride + bc;
                int remaining = width;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr, vl);

                    vfloat32m1_t new_max1 = __riscv_vfmax_vv_f32m1(vmax1, v, vl);
                    vfloat32m1_t new_min1 = __riscv_vfmin_vv_f32m1(vmax1, v, vl);
                    vmax2 = __riscv_vfmax_vv_f32m1(vmax2, new_min1, vl);
                    vmax1 = new_max1;

                    row_ptr += vl;
                    remaining -= (int)vl;
                }
            }

            vfloat32m1_t vneg_inf = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), vlmax);
            vfloat32m1_t vmax1_red = __riscv_vfredmax_vs_f32m1_f32m1(vmax1, vneg_inf, vlmax);
            max1 = __riscv_vfmv_f_s_f32m1_f32(vmax1_red);

            vbool32_t mask_max = __riscv_vmfeq_vf_f32m1_b32(vmax1, max1, vlmax);
            size_t lanes_with_max = __riscv_vcpop_m_b32(mask_max, vlmax);

            float second_largest;
            if (lanes_with_max >= 2) {
                second_largest = max1;
            } else {
                vbool32_t mask_max2 = __riscv_vmfeq_vf_f32m1_b32(vmax2, max1, vlmax);
                vbool32_t dup_mask = __riscv_vmand_mm_b32(mask_max, mask_max2, vlmax);
                if (__riscv_vcpop_m_b32(dup_mask, vlmax) != 0) {
                    second_largest = max1;
                } else {
                    vfloat32m1_t vcand = __riscv_vmerge_vvm_f32m1(vmax1, vmax2, mask_max, vlmax);
                    vfloat32m1_t vsec_red = __riscv_vfredmax_vs_f32m1_f32m1(vcand, vneg_inf, vlmax);
                    second_largest = __riscv_vfmv_f_s_f32m1_f32(vsec_red);
                }
            }

            max2 = (first > second_largest) ? first : second_largest;

            dst[out_idx++] = max1 + max2;
        }
    }
}
