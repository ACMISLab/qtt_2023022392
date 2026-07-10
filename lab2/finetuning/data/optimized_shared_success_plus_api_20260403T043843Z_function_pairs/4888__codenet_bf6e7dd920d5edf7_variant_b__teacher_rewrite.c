/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4888
 * Dataset record id: teacher::codenet_bf6e7dd920d5edf7_variant_b::grounded_direct_v1
 * sample_id: codenet_bf6e7dd920d5edf7_variant_b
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
int filter_matrix_rows_by_cross_energy(const float *src, float *dst, int rows, int cols, int stride, float min_energy)
{
    int r = 0;
    int write_r = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    while (r < rows) {
        int c = 0;
        float energy = 0.0f;

        while (c < cols) {
            int idx = r * stride + c;
            float sum = src[idx];

            if (r > 0) {
                sum += src[idx - stride];
            }
            if (r + 1 < rows) {
                sum += src[idx + stride];
            }
            if (c > 0) {
                sum += src[idx - 1];
            }
            if (c + 1 < cols) {
                sum += src[idx + 1];
            }

            energy += sum;
            c++;
        }

        if (energy >= min_energy) {
            c = 0;
            while (c < cols) {
                dst[write_r * stride + c] = src[r * stride + c];
                c++;
            }
            write_r++;
        }

        r++;
    }

    return write_r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_matrix_rows_by_cross_energy(const float *src, float *dst, int rows, int cols, int stride, float min_energy)
{
    int r = 0;
    int write_r = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    while (r < rows) {
        int base = r * stride;
        int has_up = (r > 0);
        int has_down = (r + 1 < rows);
        float energy = 0.0f;

        if (cols == 1) {
            float sum = src[base];
            if (has_up) {
                sum += src[base - stride];
            }
            if (has_down) {
                sum += src[base + stride];
            }
            energy = sum;
        } else {
            float edge0 = src[base];
            if (has_up) {
                edge0 += src[base - stride];
            }
            if (has_down) {
                edge0 += src[base + stride];
            }
            edge0 += src[base + 1];
            energy += edge0;

            int interior_len = cols - 2;
            if (interior_len > 0) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior_len);
                vfloat32m1_t venergy = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

                int offset = 0;
                while (offset + (int)vlmax <= interior_len) {
                    const float *row_ptr = src + base + 1 + offset;
                    vfloat32m1_t v_sum = __riscv_vle32_v_f32m1(row_ptr, vlmax);

                    if (has_up) {
                        vfloat32m1_t v_up = __riscv_vle32_v_f32m1(row_ptr - stride, vlmax);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_up, vlmax);
                    }
                    if (has_down) {
                        vfloat32m1_t v_down = __riscv_vle32_v_f32m1(row_ptr + stride, vlmax);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vlmax);
                    }

                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row_ptr - 1, vlmax);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row_ptr + 1, vlmax);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vlmax);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vlmax);

                    venergy = __riscv_vfadd_vv_f32m1(venergy, v_sum, vlmax);
                    offset += (int)vlmax;
                }

                int tail = interior_len - offset;
                if (tail) {
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)tail, vlmax);

                    const float *row_ptr = src + base + 1 + offset;
                    vfloat32m1_t v_sum = __riscv_vle32_v_f32m1_m(m, row_ptr, vlmax);

                    if (has_up) {
                        vfloat32m1_t v_up = __riscv_vle32_v_f32m1_m(m, row_ptr - stride, vlmax);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_up, vlmax);
                    }
                    if (has_down) {
                        vfloat32m1_t v_down = __riscv_vle32_v_f32m1_m(m, row_ptr + stride, vlmax);
                        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vlmax);
                    }

                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1_m(m, row_ptr - 1, vlmax);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1_m(m, row_ptr + 1, vlmax);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vlmax);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vlmax);

                    venergy = __riscv_vfadd_vv_f32m1_m(m, venergy, v_sum, vlmax);
                }

                vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(venergy, z, vlmax);
                energy += __riscv_vfmv_f_s_f32m1_f32(red);
            }

            float edge_last = src[base + cols - 1];
            if (has_up) {
                edge_last += src[base - stride + cols - 1];
            }
            if (has_down) {
                edge_last += src[base + stride + cols - 1];
            }
            edge_last += src[base + cols - 2];
            energy += edge_last;
        }

        if (energy >= min_energy) {
            int src_base = r * stride;
            int dst_base = write_r * stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src + src_base + c, vl);
                __riscv_vse32_v_f32m1(dst + dst_base + c, v, vl);
                c += (int)vl;
            }
            write_r++;
        }

        r++;
    }

    return write_r;
}
