/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0544
 * Dataset record id: teacher::codenet_11bf710279a48c1e_variant_b::grounded_direct_v1
 * sample_id: codenet_11bf710279a48c1e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void tile_weighted_stencil_i32(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }
    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int acc = src[r * src_stride + c] * 4;
                    int w = 4;

                    if (r > 0) {
                        acc += src[(r - 1) * src_stride + c] * 2;
                        w += 2;
                    }
                    if (r + 1 < rows) {
                        acc += src[(r + 1) * src_stride + c] * 2;
                        w += 2;
                    }
                    if (c > 0) {
                        acc += src[r * src_stride + (c - 1)] * 2;
                        w += 2;
                    }
                    if (c + 1 < cols) {
                        acc += src[r * src_stride + (c + 1)] * 2;
                        w += 2;
                    }

                    if (r > 0 && c > 0) {
                        acc += src[(r - 1) * src_stride + (c - 1)];
                        w += 1;
                    }
                    if (r > 0 && c + 1 < cols) {
                        acc += src[(r - 1) * src_stride + (c + 1)];
                        w += 1;
                    }
                    if (r + 1 < rows && c > 0) {
                        acc += src[(r + 1) * src_stride + (c - 1)];
                        w += 1;
                    }
                    if (r + 1 < rows && c + 1 < cols) {
                        acc += src[(r + 1) * src_stride + (c + 1)];
                        w += 1;
                    }

                    int v = acc / w;
                    if (r > 0) {
                        int above = dst[(r - 1) * dst_stride + c];
                        if (v < above - 64) {
                            v = above - 64;
                        }
                    }

                    dst[r * dst_stride + c] = v;
                    c++;
                }
                r++;
            }

            bc = c_end;
        }

        br = r_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tile_weighted_stencil_i32(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }
    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;

                int inner_start = bc;
                int inner_end = c_end;
                if (inner_start < 1) {
                    inner_start = 1;
                }
                if (inner_end > cols - 1) {
                    inner_end = cols - 1;
                }
                if (r <= 0 || r + 1 >= rows) {
                    inner_start = bc;
                    inner_end = bc;
                }

                while (c < inner_start) {
                    int acc = src[r * src_stride + c] * 4;
                    int w = 4;

                    if (r > 0) {
                        acc += src[(r - 1) * src_stride + c] * 2;
                        w += 2;
                    }
                    if (r + 1 < rows) {
                        acc += src[(r + 1) * src_stride + c] * 2;
                        w += 2;
                    }
                    if (c > 0) {
                        acc += src[r * src_stride + (c - 1)] * 2;
                        w += 2;
                    }
                    if (c + 1 < cols) {
                        acc += src[r * src_stride + (c + 1)] * 2;
                        w += 2;
                    }

                    if (r > 0 && c > 0) {
                        acc += src[(r - 1) * src_stride + (c - 1)];
                        w += 1;
                    }
                    if (r > 0 && c + 1 < cols) {
                        acc += src[(r - 1) * src_stride + (c + 1)];
                        w += 1;
                    }
                    if (r + 1 < rows && c > 0) {
                        acc += src[(r + 1) * src_stride + (c - 1)];
                        w += 1;
                    }
                    if (r + 1 < rows && c + 1 < cols) {
                        acc += src[(r + 1) * src_stride + (c + 1)];
                        w += 1;
                    }

                    int v = acc / w;
                    if (r > 0) {
                        int above = dst[(r - 1) * dst_stride + c];
                        if (v < above - 64) {
                            v = above - 64;
                        }
                    }

                    dst[r * dst_stride + c] = v;
                    c++;
                }

                while (c < inner_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));

                    const int *row_m1 = src + (r - 1) * src_stride + c;
                    const int *row_0 = src + r * src_stride + c;
                    const int *row_p1 = src + (r + 1) * src_stride + c;

                    vint32m1_t v_top = __riscv_vle32_v_i32m1(row_m1, vl);
                    vint32m1_t v_mid = __riscv_vle32_v_i32m1(row_0, vl);
                    vint32m1_t v_bot = __riscv_vle32_v_i32m1(row_p1, vl);
                    vint32m1_t v_left = __riscv_vle32_v_i32m1(row_0 - 1, vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1(row_0 + 1, vl);
                    vint32m1_t v_tl = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
                    vint32m1_t v_tr = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
                    vint32m1_t v_bl = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
                    vint32m1_t v_br = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

                    vint32m1_t acc = __riscv_vadd_vv_i32m1(v_mid, v_mid, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, acc, vl);

                    vint32m1_t t = __riscv_vadd_vv_i32m1(v_top, v_bot, vl);
                    t = __riscv_vadd_vv_i32m1(t, t, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, t, vl);

                    t = __riscv_vadd_vv_i32m1(v_left, v_right, vl);
                    t = __riscv_vadd_vv_i32m1(t, t, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, t, vl);

                    t = __riscv_vadd_vv_i32m1(v_tl, v_tr, vl);
                    t = __riscv_vadd_vv_i32m1(t, v_bl, vl);
                    t = __riscv_vadd_vv_i32m1(t, v_br, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, t, vl);

                    int *dst_row = dst + r * dst_stride + c;
                    vint32m1_t vsign = __riscv_vsra_vx_i32m1(acc, 31, vl);
                    vint32m1_t vbias = __riscv_vand_vx_i32m1(vsign, 15, vl);
                    vint32m1_t vadj = __riscv_vadd_vv_i32m1(acc, vbias, vl);
                    vint32m1_t v = __riscv_vsra_vx_i32m1(vadj, 4, vl);

                    vint32m1_t v_above = __riscv_vle32_v_i32m1(dst + (r - 1) * dst_stride + c, vl);
                    vint32m1_t v_min = __riscv_vsub_vx_i32m1(v_above, 64, vl);
                    vbool32_t clamp = __riscv_vmslt_vv_i32m1_b32(v, v_min, vl);
                    v = __riscv_vmerge_vvm_i32m1(v, v_min, clamp, vl);
                    __riscv_vse32_v_i32m1(dst_row, v, vl);

                    c += (int)vl;
                }

                while (c < c_end) {
                    int acc = src[r * src_stride + c] * 4;
                    int w = 4;

                    if (r > 0) {
                        acc += src[(r - 1) * src_stride + c] * 2;
                        w += 2;
                    }
                    if (r + 1 < rows) {
                        acc += src[(r + 1) * src_stride + c] * 2;
                        w += 2;
                    }
                    if (c > 0) {
                        acc += src[r * src_stride + (c - 1)] * 2;
                        w += 2;
                    }
                    if (c + 1 < cols) {
                        acc += src[r * src_stride + (c + 1)] * 2;
                        w += 2;
                    }

                    if (r > 0 && c > 0) {
                        acc += src[(r - 1) * src_stride + (c - 1)];
                        w += 1;
                    }
                    if (r > 0 && c + 1 < cols) {
                        acc += src[(r - 1) * src_stride + (c + 1)];
                        w += 1;
                    }
                    if (r + 1 < rows && c > 0) {
                        acc += src[(r + 1) * src_stride + (c - 1)];
                        w += 1;
                    }
                    if (r + 1 < rows && c + 1 < cols) {
                        acc += src[(r + 1) * src_stride + (c + 1)];
                        w += 1;
                    }

                    int v = acc / w;
                    if (r > 0) {
                        int above = dst[(r - 1) * dst_stride + c];
                        if (v < above - 64) {
                            v = above - 64;
                        }
                    }

                    dst[r * dst_stride + c] = v;
                    c++;
                }

                r++;
            }

            bc = c_end;
        }

        br = r_end;
    }
}
