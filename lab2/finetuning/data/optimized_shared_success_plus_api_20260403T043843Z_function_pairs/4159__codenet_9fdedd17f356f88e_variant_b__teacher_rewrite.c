/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4159
 * Dataset record id: teacher::codenet_9fdedd17f356f88e_variant_b::grounded_direct_v1
 * sample_id: codenet_9fdedd17f356f88e_variant_b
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
void accumulate_tiled_neighbors(const int *src, int *dst, int rows, int cols, int tile)
{
    if (rows <= 0 || cols <= 0 || tile <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        dst[i] = 0;
    }

    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = base + c;
                    int sum = src[idx];

                    if (r > 0) {
                        sum += src[idx - cols];
                    }
                    if (r + 1 < rows) {
                        sum += src[idx + cols];
                    }
                    if (c > 0) {
                        sum += src[idx - 1];
                    }
                    if (c + 1 < cols) {
                        sum += src[idx + 1];
                    }

                    dst[idx] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_tiled_neighbors(const int *src, int *dst, int rows, int cols, int tile)
{
    if (rows <= 0 || cols <= 0 || tile <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + i, vzero, vl);
        i += (int)vl;
    }

    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int inner_start = (bc < 1) ? 1 : bc;
            int inner_end = (c_end > (cols - 1)) ? (cols - 1) : c_end;
            if (inner_start > c_end) {
                inner_start = c_end;
            }
            if (inner_end < inner_start) {
                inner_end = inner_start;
            }

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;

                for (int c = bc; c < inner_start; ++c) {
                    int idx = base + c;
                    int sum = src[idx];
                    if (r > 0) {
                        sum += src[idx - cols];
                    }
                    if (r + 1 < rows) {
                        sum += src[idx + cols];
                    }
                    if (c > 0) {
                        sum += src[idx - 1];
                    }
                    if (c + 1 < cols) {
                        sum += src[idx + 1];
                    }
                    dst[idx] = sum;
                }

                int c = inner_start;
                if (r > 0 && r + 1 < rows) {
                    for (; c < inner_end;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
                        int idx = base + c;

                        vint32m1_t vsum = __riscv_vle32_v_i32m1(src + idx, vl);
                        vint32m1_t vup = __riscv_vle32_v_i32m1(src + idx - cols, vl);
                        vint32m1_t vdown = __riscv_vle32_v_i32m1(src + idx + cols, vl);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(src + idx - 1, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(src + idx + 1, vl);

                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                        __riscv_vse32_v_i32m1(dst + idx, vsum, vl);
                        c += (int)vl;
                    }
                } else if (r > 0) {
                    for (; c < inner_end;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
                        int idx = base + c;

                        vint32m1_t vsum = __riscv_vle32_v_i32m1(src + idx, vl);
                        vint32m1_t vup = __riscv_vle32_v_i32m1(src + idx - cols, vl);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(src + idx - 1, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(src + idx + 1, vl);

                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                        __riscv_vse32_v_i32m1(dst + idx, vsum, vl);
                        c += (int)vl;
                    }
                } else if (r + 1 < rows) {
                    for (; c < inner_end;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
                        int idx = base + c;

                        vint32m1_t vsum = __riscv_vle32_v_i32m1(src + idx, vl);
                        vint32m1_t vdown = __riscv_vle32_v_i32m1(src + idx + cols, vl);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(src + idx - 1, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(src + idx + 1, vl);

                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                        __riscv_vse32_v_i32m1(dst + idx, vsum, vl);
                        c += (int)vl;
                    }
                } else {
                    for (; c < inner_end;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
                        int idx = base + c;

                        vint32m1_t vsum = __riscv_vle32_v_i32m1(src + idx, vl);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(src + idx - 1, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(src + idx + 1, vl);

                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                        __riscv_vse32_v_i32m1(dst + idx, vsum, vl);
                        c += (int)vl;
                    }
                }

                for (int cc = inner_end; cc < c_end; ++cc) {
                    int idx = base + cc;
                    int sum = src[idx];
                    if (r > 0) {
                        sum += src[idx - cols];
                    }
                    if (r + 1 < rows) {
                        sum += src[idx + cols];
                    }
                    if (cc > 0) {
                        sum += src[idx - 1];
                    }
                    if (cc + 1 < cols) {
                        sum += src[idx + 1];
                    }
                    dst[idx] = sum;
                }
            }
        }
    }
}
