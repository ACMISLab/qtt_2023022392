/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2349
 * Dataset record id: teacher::codenet_5556f26e5685ec19_variant_b::grounded_direct_v1
 * sample_id: codenet_5556f26e5685ec19_variant_b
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
void swapped_row_box_filter(int rows, int cols, int r1, int r2, const float *input, float *output) {
    int do_swap = (r1 >= 0 && r1 < rows && r2 >= 0 && r2 < rows && r1 != r2);

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            float sum = 0.0f;
            int count = 0;

            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }

                int src_row = ni;
                if (do_swap) {
                    if (ni == r1) {
                        src_row = r2;
                    } else if (ni == r2) {
                        src_row = r1;
                    }
                }

                int row_base = src_row * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += input[row_base + nj];
                    ++count;
                }
            }

            output[i * cols + j] = (count > 0) ? (sum / (float)count) : 0.0f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void swapped_row_box_filter(int rows, int cols, int r1, int r2, const float *input, float *output)
{
    int do_swap = (r1 >= 0 && r1 < rows && r2 >= 0 && r2 < rows && r1 != r2);

    for (int i = 0; i < rows; ++i) {
        int count_rows = 1;

        int src_mid = i;
        if (do_swap) {
            if (src_mid == r1) {
                src_mid = r2;
            } else if (src_mid == r2) {
                src_mid = r1;
            }
        }
        const float *row_mid = input + src_mid * cols;
        const float *row_up = 0;
        const float *row_dn = 0;

        if (i > 0) {
            count_rows++;
            int src_up = i - 1;
            if (do_swap) {
                if (src_up == r1) {
                    src_up = r2;
                } else if (src_up == r2) {
                    src_up = r1;
                }
            }
            row_up = input + src_up * cols;
        }

        if (i + 1 < rows) {
            count_rows++;
            int src_dn = i + 1;
            if (do_swap) {
                if (src_dn == r1) {
                    src_dn = r2;
                } else if (src_dn == r2) {
                    src_dn = r1;
                }
            }
            row_dn = input + src_dn * cols;
        }

        float *out_row = output + i * cols;

        if (cols >= 1) {
            int count_cols = (cols == 1) ? 1 : 2;
            float sum = row_mid[0];
            if (cols > 1) {
                sum += row_mid[1];
            }
            if (row_up) {
                sum += row_up[0];
                if (cols > 1) {
                    sum += row_up[1];
                }
            }
            if (row_dn) {
                sum += row_dn[0];
                if (cols > 1) {
                    sum += row_dn[1];
                }
            }
            out_row[0] = sum / (float)(count_rows * count_cols);
        }

        if (cols >= 2) {
            int j = cols - 1;
            float sum = row_mid[j] + row_mid[j - 1];
            if (row_up) {
                sum += row_up[j] + row_up[j - 1];
            }
            if (row_dn) {
                sum += row_dn[j] + row_dn[j - 1];
            }
            out_row[j] = sum / (float)(count_rows * 2);
        }

        if (cols >= 3) {
            int j = 1;
            float inv_count = 1.0f / (float)(count_rows * 3);
            while (j < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

                const float *pm = row_mid + j;
                vfloat32m1_t acc = __riscv_vle32_v_f32m1(pm - 1, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pm, vl), vl);
                acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pm + 1, vl), vl);

                if (row_up) {
                    const float *pu = row_up + j;
                    acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pu - 1, vl), vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pu, vl), vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pu + 1, vl), vl);
                }

                if (row_dn) {
                    const float *pd = row_dn + j;
                    acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pd - 1, vl), vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pd, vl), vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, __riscv_vle32_v_f32m1(pd + 1, vl), vl);
                }

                acc = __riscv_vfmul_vf_f32m1(acc, inv_count, vl);
                __riscv_vse32_v_f32m1(out_row + j, acc, vl);
                j += (int)vl;
            }
        }
    }
}
