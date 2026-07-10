/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4244
 * Dataset record id: teacher::codenet_a300d1278264cd7f_variant_b::grounded_direct_v1
 * sample_id: codenet_a300d1278264cd7f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void build_block_multiples_map(const int *seed, int rows, int cols, int *score) {
    if (!seed || !score || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_offset = r * cols;
        for (int c = 0; c < cols; ++c) {
            score[row_offset + c] = 0;
        }
    }

    const int block_h = 8;
    const int block_w = 8;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int step = seed[row_offset + c];
                    if (step <= 1) {
                        continue;
                    }

                    for (int rr = r + step; rr < rows; rr += step) {
                        score[rr * cols + c] += 1;
                    }
                    for (int cc = c + step; cc < cols; cc += step) {
                        score[row_offset + cc] += 1;
                    }
                }
            }
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        int row_offset = r * cols;
        for (int c = 1; c + 1 < cols; ++c) {
            int idx = row_offset + c;
            int neighborhood = score[idx - cols] + score[idx + cols] + score[idx - 1] + score[idx + 1];
            score[idx] += neighborhood >> 2;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_block_multiples_map(const int *seed, int rows, int cols, int *score)
{
    if (!seed || !score || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_offset = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(score + row_offset + c), vzero, vl);
            c += (int)vl;
        }
    }

    const int block_h = 8;
    const int block_w = 8;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int step = seed[row_offset + c];
                    if (step <= 1) {
                        continue;
                    }

                    {
                        int rr = r + step;
                        int remaining = (rows - rr + step - 1) / step;
                        int32_t *ptr = (int32_t *)(score + rr * cols + c);
                        const ptrdiff_t stride =
                            (ptrdiff_t)step * (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                            vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, stride, vl);
                            v = __riscv_vadd_vx_i32m1(v, 1, vl);
                            __riscv_vsse32_v_i32m1(ptr, stride, v, vl);
                            ptr += (ptrdiff_t)step * (ptrdiff_t)cols * (ptrdiff_t)vl;
                            remaining -= (int)vl;
                        }
                    }
                    {
                        int cc = c + step;
                        int remaining = (cols - cc + step - 1) / step;
                        int32_t *ptr = (int32_t *)(score + row_offset + cc);
                        const ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                            vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, stride, vl);
                            v = __riscv_vadd_vx_i32m1(v, 1, vl);
                            __riscv_vsse32_v_i32m1(ptr, stride, v, vl);
                            ptr += (ptrdiff_t)step * (ptrdiff_t)vl;
                            remaining -= (int)vl;
                        }
                    }
                }
            }
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        int row_offset = r * cols;
        for (int c = 1; c + 1 < cols; ++c) {
            int idx = row_offset + c;
            int neighborhood = score[idx - cols] + score[idx + cols] + score[idx - 1] + score[idx + 1];
            score[idx] += neighborhood >> 2;
        }
    }
}
