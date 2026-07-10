/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6585
 * Dataset record id: teacher::codenet_198504943ec2feb3_variant_b::typed_lane_retry_v1
 * sample_id: codenet_198504943ec2feb3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int tiled_neighborhood_accumulate(const int *matrix, int *out, int rows, int cols, int tile_h, int tile_w) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (tile_h <= 0) {
        tile_h = 1;
    }
    if (tile_w <= 0) {
        tile_w = 1;
    }

    int written = 0;
    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += *(matrix + rr * cols + cc);
                        }
                    }
                    out[r * cols + c] = sum;
                    written++;
                }
            }
        }
    }
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighborhood_accumulate(const int *matrix, int *out, int rows, int cols, int tile_h, int tile_w)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (tile_h <= 0) {
        tile_h = 1;
    }
    if (tile_w <= 0) {
        tile_w = 1;
    }

    int written = 0;

    for (int br = 0; br < rows; br += tile_h) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_w) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            const int interior_start = (bc > 1) ? bc : 1;
            int interior_end = c_end;
            const int cols_minus_1 = cols - 1;
            if (interior_end > cols_minus_1) {
                interior_end = cols_minus_1;
            }
            if (interior_end < interior_start) {
                interior_end = interior_start;
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;

                const int32_t *rowm = (r > 0) ? (const int32_t *)(matrix + (r - 1) * cols) : NULL;
                const int32_t *row0 = (const int32_t *)(matrix + r * cols);
                const int32_t *rowp = (r + 1 < rows) ? (const int32_t *)(matrix + (r + 1) * cols) : NULL;

                int scalar_front_end = c_end;
                if (scalar_front_end > 1) {
                    scalar_front_end = 1;
                }
                if (scalar_front_end < bc) {
                    scalar_front_end = bc;
                }

                for (; c < scalar_front_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += matrix[rr * cols + cc];
                        }
                    }
                    out[r * cols + c] = sum;
                }

                int x = interior_start;
                while (x < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - x));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    if (rowm) {
                        const int32_t *base = rowm + (x - 1);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base + 1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base + 2, vl), vl);
                    }
                    {
                        const int32_t *base = row0 + (x - 1);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base + 1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base + 2, vl), vl);
                    }
                    if (rowp) {
                        const int32_t *base = rowp + (x - 1);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base + 1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(base + 2, vl), vl);
                    }

                    __riscv_vse32_v_i32m1((int32_t *)(out + r * cols + x), vsum, vl);
                    x += (int)vl;
                }

                for (c = interior_end; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += matrix[rr * cols + cc];
                        }
                    }
                    out[r * cols + c] = sum;
                }

                written += (c_end - bc);
            }
        }
    }

    return written;
}
