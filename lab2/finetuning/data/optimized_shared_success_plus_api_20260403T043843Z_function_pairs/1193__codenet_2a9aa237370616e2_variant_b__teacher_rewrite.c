/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1193
 * Dataset record id: teacher::codenet_2a9aa237370616e2_variant_b::grounded_direct_v1
 * sample_id: codenet_2a9aa237370616e2_variant_b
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
void depth_window_accumulate(int rows, int cols, const int in[rows][cols], int out[rows][cols], int c)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < cols; ++col) {
            out[r][col] = 0;
        }
    }

    for (int depth = 0; depth <= 3; ++depth) {
        if (depth < 3) {
            for (int i = 0; i < 10; ++i) {
                if (c >= i) {
                    int radius = (i % 2) + 1;
                    if (rows <= 2 * radius || cols <= 2 * radius) {
                        continue;
                    }

                    int kernel_size = 2 * radius + 1;
                    int norm = kernel_size * kernel_size;
                    int bias = (c - i + 1) * (depth + 1);

                    for (int r = radius; r < rows - radius; ++r) {
                        for (int col = radius; col < cols - radius; ++col) {
                            int local_sum = 0;
                            for (int dr = -radius; dr <= radius; ++dr) {
                                for (int dc = -radius; dc <= radius; ++dc) {
                                    local_sum += in[r + dr][col + dc];
                                }
                            }
                            out[r][col] += local_sum / norm + bias;
                        }
                    }
                }
            }
        } else if (depth == 3 && c < 10) {
            int edge_gain = 10 - c;

            for (int r = 0; r < rows; ++r) {
                out[r][0] += in[r][0] * edge_gain;
                if (cols > 1) {
                    out[r][cols - 1] += in[r][cols - 1] * edge_gain;
                }
            }

            for (int col = 1; col < cols - 1; ++col) {
                out[0][col] += in[0][col] * edge_gain;
                if (rows > 1) {
                    out[rows - 1][col] += in[rows - 1][col] * edge_gain;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void depth_window_accumulate(int rows, int cols, const int in[rows][cols], int out[rows][cols], int c)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int col = 0;
        while (col < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - col));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&out[r][col], vz, vl);
            col += (int)vl;
        }
    }

    for (int depth = 0; depth <= 3; ++depth) {
        if (depth < 3) {
            for (int i = 0; i < 10; ++i) {
                if (c >= i) {
                    int radius = (i % 2) + 1;
                    if (rows <= 2 * radius || cols <= 2 * radius) {
                        continue;
                    }

                    int norm = (radius == 1) ? 9 : 25;
                    int bias = (c - i + 1) * (depth + 1);

                    for (int r = radius; r < rows - radius; ++r) {
                        int col = radius;
                        int col_end = cols - radius;
                        while (col < col_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(col_end - col));
                            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                            for (int dr = -radius; dr <= radius; ++dr) {
                                for (int dc = -radius; dc <= radius; ++dc) {
                                    vint32m1_t vin = __riscv_vle32_v_i32m1(&in[r + dr][col + dc], vl);
                                    vsum = __riscv_vadd_vv_i32m1(vsum, vin, vl);
                                }
                            }
                            vint32m1_t vout_old = __riscv_vle32_v_i32m1(&out[r][col], vl);
                            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, norm, vl);
                            vavg = __riscv_vadd_vx_i32m1(vavg, bias, vl);
                            vout_old = __riscv_vadd_vv_i32m1(vout_old, vavg, vl);
                            __riscv_vse32_v_i32m1(&out[r][col], vout_old, vl);

                            col += (int)vl;
                        }
                    }
                }
            }
        } else if (c < 10) {
            int edge_gain = 10 - c;

            for (int r = 0; r < rows; ++r) {
                out[r][0] += in[r][0] * edge_gain;
                if (cols > 1) {
                    out[r][cols - 1] += in[r][cols - 1] * edge_gain;
                }
            }

            if (cols > 2) {
                int col = 1;
                int limit = cols - 1;
                while (col < limit) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - col));

                    vint32m1_t vin_top = __riscv_vle32_v_i32m1(&in[0][col], vl);
                    vint32m1_t vmul_top = __riscv_vmul_vx_i32m1(vin_top, edge_gain, vl);
                    vint32m1_t vout_top = __riscv_vle32_v_i32m1(&out[0][col], vl);
                    vout_top = __riscv_vadd_vv_i32m1(vout_top, vmul_top, vl);
                    __riscv_vse32_v_i32m1(&out[0][col], vout_top, vl);

                    if (rows > 1) {
                        vint32m1_t vin_bot = __riscv_vle32_v_i32m1(&in[rows - 1][col], vl);
                        vint32m1_t vmul_bot = __riscv_vmul_vx_i32m1(vin_bot, edge_gain, vl);
                        vint32m1_t vout_bot = __riscv_vle32_v_i32m1(&out[rows - 1][col], vl);
                        vout_bot = __riscv_vadd_vv_i32m1(vout_bot, vmul_bot, vl);
                        __riscv_vse32_v_i32m1(&out[rows - 1][col], vout_bot, vl);
                    }

                    col += (int)vl;
                }
            }
        }
    }
}
