/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6729
 * Dataset record id: teacher::codenet_35607eb8767cf889_variant_b::grounded_direct_v1
 * sample_id: codenet_35607eb8767cf889_variant_b
 * split: val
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
void tiled_neighbor_blend(const int *src, const int *bias, int *dst, int rows, int cols, int tile) {
    if (!src || !bias || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 1;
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
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }

                    int idx = r * cols + c;
                    int avg = count > 0 ? (sum / count) : 0;
                    dst[idx] = avg + bias[idx];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_blend(const int *src, const int *bias, int *dst, int rows, int cols, int tile)
{
    if (!src || !bias || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 1;
    }

    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                if (r <= 0 || r >= rows - 1 || cols < 3) {
                    for (int c = bc; c < c_end; ++c) {
                        int sum = 0;
                        int count = 0;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            const int *row_ptr = src + rr * cols;

                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += row_ptr[cc];
                                ++count;
                            }
                        }

                        int idx = r * cols + c;
                        int avg = count > 0 ? (sum / count) : 0;
                        dst[idx] = avg + bias[idx];
                    }
                    continue;
                }

                int c_left_end = c_end;
                if (c_left_end > 1) c_left_end = 1;
                for (int c = bc; c < c_end && c < c_left_end; ++c) {
                    int sum = 0;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        const int *row_ptr = src + rr * cols;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }

                    int idx = r * cols + c;
                    int avg = count > 0 ? (sum / count) : 0;
                    dst[idx] = avg + bias[idx];
                }

                int c_vec_start = bc;
                if (c_vec_start < 1) c_vec_start = 1;
                int c_vec_end = c_end;
                if (c_vec_end > cols - 1) c_vec_end = cols - 1;

                int c = c_vec_start;
                while (c < c_vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_vec_end - c));

                    const int32_t *p0 = (const int32_t *)(src + (r - 1) * cols + (c - 1));
                    const int32_t *p1 = (const int32_t *)(src + (r - 0) * cols + (c - 1));
                    const int32_t *p2 = (const int32_t *)(src + (r + 1) * cols + (c - 1));

                    vint32m1_t s00 = __riscv_vle32_v_i32m1(p0 + 0, vl);
                    vint32m1_t s01 = __riscv_vle32_v_i32m1(p0 + 1, vl);
                    vint32m1_t s02 = __riscv_vle32_v_i32m1(p0 + 2, vl);

                    vint32m1_t s10 = __riscv_vle32_v_i32m1(p1 + 0, vl);
                    vint32m1_t s11 = __riscv_vle32_v_i32m1(p1 + 1, vl);
                    vint32m1_t s12 = __riscv_vle32_v_i32m1(p1 + 2, vl);

                    vint32m1_t s20 = __riscv_vle32_v_i32m1(p2 + 0, vl);
                    vint32m1_t s21 = __riscv_vle32_v_i32m1(p2 + 1, vl);
                    vint32m1_t s22 = __riscv_vle32_v_i32m1(p2 + 2, vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(s00, s01, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, s02, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, s10, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, s11, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, s12, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, s20, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, s21, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, s22, vl);

                    vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, 9, vl);
                    const int32_t *pb = (const int32_t *)(bias + r * cols + c);
                    vint32m1_t vbias = __riscv_vle32_v_i32m1(pb, vl);
                    vint32m1_t vout = __riscv_vadd_vv_i32m1(vavg, vbias, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), vout, vl);

                    c += (int)vl;
                }

                for (int cc = c_vec_end; cc < c_end; ++cc) {
                    int sum = 0;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        const int *row_ptr = src + rr * cols;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int ccc = cc + dc;
                            if (ccc < 0 || ccc >= cols) continue;
                            sum += row_ptr[ccc];
                            ++count;
                        }
                    }

                    int idx = r * cols + cc;
                    int avg = count > 0 ? (sum / count) : 0;
                    dst[idx] = avg + bias[idx];
                }
            }
        }
    }
}
