/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2178
 * Dataset record id: teacher::codenet_4efee4c3b6b16d5e_variant_b::grounded_direct_v1
 * sample_id: codenet_4efee4c3b6b16d5e_variant_b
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
int selective_neighbor_accumulate(const float *in, float *out, int rows, int cols, int stride, float threshold)
{
    if (in == 0 || out == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int r = 0;
    int size = 0;

    while (r < rows) {
        int c = 0;
        float row_energy = 0.0f;
        const float *row_ptr = in + r * stride;
        while (c < cols) {
            float v = row_ptr[c];
            row_energy += v * v;
            c++;
        }
        if (row_energy > threshold) {
            size++;
        }
        r++;
    }

    if (size == 0) {
        r = 0;
        while (r < rows) {
            int c = 0;
            float *out_row = out + r * stride;
            while (c < cols) {
                out_row[c] = 0.0f;
                c++;
            }
            r++;
        }
        return 0;
    }

    r = 0;
    int index = 0;
    while (r < rows) {
        int c = 0;
        float row_energy = 0.0f;
        const float *row_ptr = in + r * stride;
        while (c < cols) {
            float v = row_ptr[c];
            row_energy += v * v;
            c++;
        }

        if (row_energy > threshold) {
            c = 0;
            while (c < cols) {
                float sum = in[r * stride + c];
                int count = 1;

                if (r > 0) {
                    sum += in[(r - 1) * stride + c];
                    count++;
                }
                if (r + 1 < rows) {
                    sum += in[(r + 1) * stride + c];
                    count++;
                }
                if (c > 0) {
                    sum += in[r * stride + (c - 1)];
                    count++;
                }
                if (c + 1 < cols) {
                    sum += in[r * stride + (c + 1)];
                    count++;
                }

                if (index == 0) {
                    out[r * stride + c] = sum;
                } else {
                    out[r * stride + c] = sum / (float)count;
                }
                c++;
            }
            index++;
        } else {
            c = 0;
            while (c < cols) {
                out[r * stride + c] = 0.0f;
                c++;
            }
        }

        r++;
    }

    return index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_neighbor_accumulate(const float *in, float *out, int rows, int cols, int stride, float threshold)
{
    if (in == 0 || out == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int size = 0;
    for (int r = 0; r < rows; r++) {
        const float *row_ptr = in + r * stride;
        float row_energy = 0.0f;
        for (int c = 0; c < cols; c++) {
            float v = row_ptr[c];
            row_energy += v * v;
        }
        if (row_energy > threshold) {
            size++;
        }
    }

    if (size == 0) {
        for (int r = 0; r < rows; r++) {
            float *out_row = out + r * stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                __riscv_vse32_v_f32m1(out_row + c, z, vl);
                c += (int)vl;
            }
        }
        return 0;
    }

    int index = 0;
    for (int r = 0; r < rows; r++) {
        const float *row_ptr = in + r * stride;
        float *out_row = out + r * stride;

        float row_energy = 0.0f;
        for (int c = 0; c < cols; c++) {
            float v = row_ptr[c];
            row_energy += v * v;
        }

        if (row_energy > threshold) {
            const int has_up = (r > 0);
            const int has_down = (r + 1 < rows);
            const float *up_ptr = has_up ? (in + (r - 1) * stride) : 0;
            const float *down_ptr = has_down ? (in + (r + 1) * stride) : 0;

            if (cols == 1) {
                float sum = row_ptr[0];
                int count = 1;
                if (has_up) {
                    sum += up_ptr[0];
                    count++;
                }
                if (has_down) {
                    sum += down_ptr[0];
                    count++;
                }
                out_row[0] = (index == 0) ? sum : (sum / (float)count);
            } else {
                {
                    float sum = row_ptr[0];
                    int count = 1;
                    if (has_up) {
                        sum += up_ptr[0];
                        count++;
                    }
                    if (has_down) {
                        sum += down_ptr[0];
                        count++;
                    }
                    sum += row_ptr[1];
                    count++;
                    out_row[0] = (index == 0) ? sum : (sum / (float)count);
                }

                int c = 1;
                const int interior_count = 3 + has_up + has_down;
                const float interior_denom = (float)interior_count;

                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                    vfloat32m1_t sumv = __riscv_vle32_v_f32m1(row_ptr + c, vl);

                    if (has_up) {
                        vfloat32m1_t upv = __riscv_vle32_v_f32m1(up_ptr + c, vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, upv, vl);
                    }
                    if (has_down) {
                        vfloat32m1_t downv = __riscv_vle32_v_f32m1(down_ptr + c, vl);
                        sumv = __riscv_vfadd_vv_f32m1(sumv, downv, vl);
                    }

                    vfloat32m1_t leftv = __riscv_vle32_v_f32m1(row_ptr + c - 1, vl);
                    vfloat32m1_t rightv = __riscv_vle32_v_f32m1(row_ptr + c + 1, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, leftv, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, rightv, vl);

                    if (index != 0) {
                        sumv = __riscv_vfdiv_vf_f32m1(sumv, interior_denom, vl);
                    }

                    __riscv_vse32_v_f32m1(out_row + c, sumv, vl);
                    c += (int)vl;
                }

                {
                    int last = cols - 1;
                    float sum = row_ptr[last];
                    int count = 1;
                    if (has_up) {
                        sum += up_ptr[last];
                        count++;
                    }
                    if (has_down) {
                        sum += down_ptr[last];
                        count++;
                    }
                    sum += row_ptr[last - 1];
                    count++;
                    out_row[last] = (index == 0) ? sum : (sum / (float)count);
                }
            }

            index++;
        } else {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                __riscv_vse32_v_f32m1(out_row + c, z, vl);
                c += (int)vl;
            }
        }
    }

    return index;
}
