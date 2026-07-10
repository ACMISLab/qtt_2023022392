/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3655
 * Dataset record id: teacher::codenet_8c04e1aba13a4aba_variant_b::grounded_direct_v1
 * sample_id: codenet_8c04e1aba13a4aba_variant_b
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
void block_neighborhood_accumulate(const float *src, float *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    float sum = src[r * stride + c];

                    if (r > 0) {
                        sum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * stride + c];
                    }
                    if (c > 0) {
                        sum += src[r * stride + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        sum += src[r * stride + (c + 1)];
                    }

                    dst[r * stride + c] = sum;
                    c++;
                }
                r++;
            }

            bc += 4;
        }

        br += 4;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_accumulate(const float *src, float *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *row = src + (ptrdiff_t)r * stride;
        float *out = dst + (ptrdiff_t)r * stride;
        const float *row_up = (r > 0) ? (src + (ptrdiff_t)(r - 1) * stride) : (const float *)0;
        const float *row_down = (r + 1 < rows) ? (src + (ptrdiff_t)(r + 1) * stride) : (const float *)0;
        const int have_up = (row_up != (const float *)0);
        const int have_down = (row_down != (const float *)0);

        if (cols == 1) {
            float sum = row[0];
            if (row_up) sum += row_up[0];
            if (row_down) sum += row_down[0];
            out[0] = sum;
            continue;
        }

        {
            float sum = row[0];
            if (row_up) sum += row_up[0];
            if (row_down) sum += row_down[0];
            sum += row[1];
            out[0] = sum;
        }

        int c = 1;
        int interior_end = cols - 1;
        if (have_up) {
            if (have_down) {
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vfloat32m1_t v_sum = __riscv_vle32_v_f32m1(row + c, vl);
                    vfloat32m1_t v_up = __riscv_vle32_v_f32m1(row_up + c, vl);
                    vfloat32m1_t v_down = __riscv_vle32_v_f32m1(row_down + c, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_up, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vl);

                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row + (c - 1), vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row + (c + 1), vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                    __riscv_vse32_v_f32m1(out + c, v_sum, vl);
                    c += (int)vl;
                }
            } else {
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vfloat32m1_t v_sum = __riscv_vle32_v_f32m1(row + c, vl);
                    vfloat32m1_t v_up = __riscv_vle32_v_f32m1(row_up + c, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_up, vl);

                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row + (c - 1), vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row + (c + 1), vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                    __riscv_vse32_v_f32m1(out + c, v_sum, vl);
                    c += (int)vl;
                }
            }
        } else {
            if (have_down) {
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vfloat32m1_t v_sum = __riscv_vle32_v_f32m1(row + c, vl);
                    vfloat32m1_t v_down = __riscv_vle32_v_f32m1(row_down + c, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_down, vl);

                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row + (c - 1), vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row + (c + 1), vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                    __riscv_vse32_v_f32m1(out + c, v_sum, vl);
                    c += (int)vl;
                }
            } else {
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vfloat32m1_t v_sum = __riscv_vle32_v_f32m1(row + c, vl);
                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row + (c - 1), vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row + (c + 1), vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vfadd_vv_f32m1(v_sum, v_right, vl);

                    __riscv_vse32_v_f32m1(out + c, v_sum, vl);
                    c += (int)vl;
                }
            }
        }

        {
            int last = cols - 1;
            float sum = row[last];
            if (row_up) sum += row_up[last];
            if (row_down) sum += row_down[last];
            sum += row[last - 1];
            out[last] = sum;
        }
    }
}
