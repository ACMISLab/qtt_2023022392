/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1561
 * Dataset record id: teacher::codenet_37ad3935c5b3377f_variant_b::grounded_direct_v1
 * sample_id: codenet_37ad3935c5b3377f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
void classify_and_repack_matrix_rows(const int *matrix, int rows, int cols, int low_threshold, int high_threshold, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            int sum = matrix[idx];
            int count = 1;

            if (r > 0) {
                sum += matrix[(r - 1) * cols + c];
                count++;
            }
            if (r + 1 < rows) {
                sum += matrix[(r + 1) * cols + c];
                count++;
            }
            if (c > 0) {
                sum += matrix[r * cols + (c - 1)];
                count++;
            }
            if (c + 1 < cols) {
                sum += matrix[r * cols + (c + 1)];
                count++;
            }

            int avg = sum / count;
            if (avg < low_threshold) {
                out[idx] = 0;
            } else if (avg >= high_threshold) {
                out[idx] = 2;
            } else {
                out[idx] = 1;
            }
            c++;
        }

        int base = r * cols;
        int read = 0;
        int write_low = 0;
        while (read < cols) {
            int cur = out[base + read];
            if (cur == 0) {
                int tmp = out[base + write_low];
                out[base + write_low] = cur;
                out[base + read] = tmp;
                write_low++;
            }
            read++;
        }

        read = cols - 1;
        int write_high = cols - 1;
        while (read >= write_low) {
            int cur = out[base + read];
            if (cur == 2) {
                int tmp = out[base + write_high];
                out[base + write_high] = cur;
                out[base + read] = tmp;
                write_high--;
            }
            read--;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void classify_and_repack_matrix_rows(const int *matrix, int rows, int cols, int low_threshold, int high_threshold, int *out)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; r++) {
        int base = r * cols;

        const int *row = matrix + base;
        const int *row_up = (r > 0) ? (matrix + (r - 1) * cols) : (const int *)0;
        const int *row_down = (r + 1 < rows) ? (matrix + (r + 1) * cols) : (const int *)0;

        int has_up = (r > 0);
        int has_down = (r + 1 < rows);

        if (cols == 1) {
            int sum = row[0];
            int count = 1;
            if (has_up) {
                sum += row_up[0];
                count++;
            }
            if (has_down) {
                sum += row_down[0];
                count++;
            }
            {
                int avg = sum / count;
                if (avg < low_threshold) {
                    out[base] = 0;
                } else if (avg >= high_threshold) {
                    out[base] = 2;
                } else {
                    out[base] = 1;
                }
            }
        } else {
            {
                int sum = row[0];
                int count = 1;
                if (has_up) {
                    sum += row_up[0];
                    count++;
                }
                if (has_down) {
                    sum += row_down[0];
                    count++;
                }
                sum += row[1];
                count++;
                {
                    int avg = sum / count;
                    if (avg < low_threshold) {
                        out[base] = 0;
                    } else if (avg >= high_threshold) {
                        out[base] = 2;
                    } else {
                        out[base] = 1;
                    }
                }
            }

            {
                int last = cols - 1;
                int sum = row[last];
                int count = 1;
                if (has_up) {
                    sum += row_up[last];
                    count++;
                }
                if (has_down) {
                    sum += row_down[last];
                    count++;
                }
                sum += row[last - 1];
                count++;
                {
                    int avg = sum / count;
                    if (avg < low_threshold) {
                        out[base + last] = 0;
                    } else if (avg >= high_threshold) {
                        out[base + last] = 2;
                    } else {
                        out[base + last] = 1;
                    }
                }
            }

            if (cols > 2) {
                const int32_t *row32 = (const int32_t *)row;
                const int32_t *up32 = (const int32_t *)row_up;
                const int32_t *down32 = (const int32_t *)row_down;
                int32_t *out32 = (int32_t *)out;
                int count_interior = 3 + has_up + has_down;

                int c = 1;
                int last_interior = cols - 2;

                while (c <= last_interior) {
                    size_t avl = (size_t)(cols - 1 - c);
                    size_t vl = __riscv_vsetvl_e32m1(avl);

                    vint32m1_t vsum = __riscv_vle32_v_i32m1(row32 + c, vl);

                    if (has_up) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1(up32 + c, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    }
                    if (has_down) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1(down32 + c, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    }

                    {
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(row32 + (c - 1), vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(row32 + (c + 1), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    }

                    vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, count_interior, vl);

                    vint32m1_t vcls = __riscv_vmv_v_x_i32m1(1, vl);
                    vbool32_t m_high = __riscv_vmsge_vx_i32m1_b32(vavg, high_threshold, vl);
                    vcls = __riscv_vmerge_vxm_i32m1(vcls, 2, m_high, vl);
                    vbool32_t m_low = __riscv_vmslt_vx_i32m1_b32(vavg, low_threshold, vl);
                    vcls = __riscv_vmerge_vxm_i32m1(vcls, 0, m_low, vl);

                    __riscv_vse32_v_i32m1(out32 + base + c, vcls, vl);

                    c += (int)vl;
                }
            }
        }

        {
            int read = 0;
            int write_low = 0;
            while (read < cols) {
                int cur = out[base + read];
                if (cur == 0) {
                    int tmp = out[base + write_low];
                    out[base + write_low] = cur;
                    out[base + read] = tmp;
                    write_low++;
                }
                read++;
            }

            read = cols - 1;
            int write_high = cols - 1;
            while (read >= write_low) {
                int cur = out[base + read];
                if (cur == 2) {
                    int tmp = out[base + write_high];
                    out[base + write_high] = cur;
                    out[base + read] = tmp;
                    write_high--;
                }
                read--;
            }
        }
    }
}
