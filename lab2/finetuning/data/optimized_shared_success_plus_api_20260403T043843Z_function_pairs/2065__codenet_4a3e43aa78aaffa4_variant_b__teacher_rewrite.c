/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2065
 * Dataset record id: teacher::codenet_4a3e43aa78aaffa4_variant_b::grounded_direct_v1
 * sample_id: codenet_4a3e43aa78aaffa4_variant_b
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
void shifted_box3x3_sum(const int *matrix, int *out, int rows, int cols, int k) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int row_shift = (k + rr) % cols;
                if (row_shift < 0) {
                    row_shift += cols;
                }

                const int *row_ptr = matrix + rr * cols;

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int src_c = cc - row_shift;
                    if (src_c < 0) {
                        src_c += cols;
                    }

                    sum += row_ptr[src_c];
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shifted_box3x3_sum(const int *matrix, int *out, int rows, int cols, int k)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);
        int c0 = 0;
        for (; c0 + (int)vlmax <= cols; c0 += (int)vlmax) {
            __riscv_vse32_v_i32m1(out_row + c0, vz, vlmax);
        }
        if (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            __riscv_vse32_v_i32m1(out_row + c0, vz, vl);
        }

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }

            int row_shift = (k + rr) % cols;
            if (row_shift < 0) {
                row_shift += cols;
            }

            const int *row_ptr = matrix + rr * cols;

            for (int dc = -1; dc <= 1; ++dc) {
                int c_start = (dc < 0) ? -dc : 0;
                int c_end = (dc > 0) ? (cols - dc) : cols;
                if (c_start >= c_end) {
                    continue;
                }

                int c = c_start;
                int src = c + dc - row_shift;
                if (src < 0) {
                    src += cols;
                } else if (src >= cols) {
                    src -= cols;
                }

                while (c < c_end) {
                    int run = c_end - c;
                    int to_wrap = cols - src;
                    if (run > to_wrap) {
                        run = to_wrap;
                    }

                    int t = 0;
                    while (t + (int)vlmax <= run) {
                        size_t vl = vlmax;
                        vint32m1_t vsrc = __riscv_vle32_v_i32m1(row_ptr + src + t, vl);
                        vint32m1_t vdst = __riscv_vle32_v_i32m1(out_row + c + t, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                        __riscv_vse32_v_i32m1(out_row + c + t, vsum, vl);
                        t += (int)vl;
                    }
                    if (t < run) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(run - t));
                        vint32m1_t vsrc = __riscv_vle32_v_i32m1(row_ptr + src + t, vl);
                        vint32m1_t vdst = __riscv_vle32_v_i32m1(out_row + c + t, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                        __riscv_vse32_v_i32m1(out_row + c + t, vsum, vl);
                    }

                    c += run;
                    src += run;
                    if (src == cols) {
                        src = 0;
                    }
                }
            }
        }
    }
}
