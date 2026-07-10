/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3383
 * Dataset record id: teacher::codenet_80c5d7bab42886f7_variant_b::grounded_direct_v1
 * sample_id: codenet_80c5d7bab42886f7_variant_b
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
int partition_rows_and_cross_accumulate(float *matrix, float *out, int rows, int cols, float pivot) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_swaps = 0;
    int r = 0;

    while (r < rows) {
        float *row = matrix + r * cols;
        int i = 0;
        int j = cols - 1;

        while (1) {
            while (i < cols && row[i] < pivot) {
                i++;
            }
            while (j >= 0 && row[j] > pivot) {
                j--;
            }
            if (i >= j) {
                break;
            }

            float tmp = row[i];
            row[i] = row[j];
            row[j] = tmp;
            i++;
            j--;
            total_swaps++;
        }

        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            float acc = matrix[idx];

            if (r > 0) {
                acc += matrix[idx - cols];
            }
            if (r + 1 < rows) {
                acc += matrix[idx + cols];
            }
            if (c > 0) {
                acc += matrix[idx - 1];
            }
            if (c + 1 < cols) {
                acc += matrix[idx + 1];
            }

            out[idx] = acc;
            c++;
        }
        r++;
    }

    return total_swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_rows_and_cross_accumulate(float *matrix, float *out, int rows, int cols, float pivot)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_swaps = 0;
    int r = 0;

    while (r < rows) {
        float *row = matrix + r * cols;
        int i = 0;
        int j = cols - 1;

        while (1) {
            while (i < cols && row[i] < pivot) {
                i++;
            }
            while (j >= 0 && row[j] > pivot) {
                j--;
            }
            if (i >= j) {
                break;
            }

            float tmp = row[i];
            row[i] = row[j];
            row[j] = tmp;
            i++;
            j--;
            total_swaps++;
        }

        r++;
    }

    if (out == matrix) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int idx = r * cols + c;
                float acc = matrix[idx];

                if (r > 0) {
                    acc += matrix[idx - cols];
                }
                if (r + 1 < rows) {
                    acc += matrix[idx + cols];
                }
                if (c > 0) {
                    acc += matrix[idx - 1];
                }
                if (c + 1 < cols) {
                    acc += matrix[idx + 1];
                }

                out[idx] = acc;
                c++;
            }
            r++;
        }
        return total_swaps;
    }

    r = 0;
    while (r < rows) {
        int base = r * cols;
        const float *row = matrix + base;
        float *out_row = out + base;
        const float *up_row = (r > 0) ? (row - cols) : (const float *)0;
        const float *down_row = (r + 1 < rows) ? (row + cols) : (const float *)0;

        if (cols == 1) {
            float acc = row[0];
            if (up_row) {
                acc += up_row[0];
            }
            if (down_row) {
                acc += down_row[0];
            }
            out_row[0] = acc;
            r++;
            continue;
        }

        {
            float acc0 = row[0];
            if (up_row) {
                acc0 += up_row[0];
            }
            if (down_row) {
                acc0 += down_row[0];
            }
            acc0 += row[1];
            out_row[0] = acc0;
        }

        int interior = cols - 2;
        int c = 1;
        while (interior > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)interior);

            const float *center_ptr = row + c;
            vfloat32m1_t accv = __riscv_vle32_v_f32m1(center_ptr, vl);

            if (up_row) {
                vfloat32m1_t upv = __riscv_vle32_v_f32m1(up_row + c, vl);
                accv = __riscv_vfadd_vv_f32m1(accv, upv, vl);
            }
            if (down_row) {
                vfloat32m1_t downv = __riscv_vle32_v_f32m1(down_row + c, vl);
                accv = __riscv_vfadd_vv_f32m1(accv, downv, vl);
            }

            {
                vfloat32m1_t leftv = __riscv_vle32_v_f32m1(center_ptr - 1, vl);
                vfloat32m1_t rightv = __riscv_vle32_v_f32m1(center_ptr + 1, vl);
                accv = __riscv_vfadd_vv_f32m1(accv, leftv, vl);
                accv = __riscv_vfadd_vv_f32m1(accv, rightv, vl);
            }

            __riscv_vse32_v_f32m1(out_row + c, accv, vl);

            c += (int)vl;
            interior -= (int)vl;
        }

        {
            int last = cols - 1;
            float accl = row[last];
            if (up_row) {
                accl += up_row[last];
            }
            if (down_row) {
                accl += down_row[last];
            }
            accl += row[last - 1];
            out_row[last] = accl;
        }

        r++;
    }

    return total_swaps;
}
