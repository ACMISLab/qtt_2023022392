/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1699
 * Dataset record id: teacher::codenet_3c6183580fbdb7b0_variant_b::grounded_direct_v1
 * sample_id: codenet_3c6183580fbdb7b0_variant_b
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
int matrix_block_neighbor_prefix(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    int updated = 0;

    for (int br = 0; br < rows; br += 4) {
        int r_limit = br + 4;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_limit = bc + 4;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r < r_limit; ++r) {
                const int *src_row = src + r * src_stride;
                int *dst_row = dst + r * dst_stride;

                for (int c = bc; c < c_limit; ++c) {
                    int nsum = src_row[c];
                    if (r > 0) {
                        nsum += src[(r - 1) * src_stride + c];
                    }
                    if (c > 0) {
                        nsum += src_row[c - 1];
                    }
                    if (r + 1 < rows) {
                        nsum += src[(r + 1) * src_stride + c];
                    }
                    if (c + 1 < cols) {
                        nsum += src_row[c + 1];
                    }

                    int acc = nsum;
                    if (r > 0) {
                        acc += dst[(r - 1) * dst_stride + c];
                    }
                    if (c > 0) {
                        acc += dst_row[c - 1];
                    }
                    if (r > 0 && c > 0) {
                        acc -= dst[(r - 1) * dst_stride + (c - 1)];
                    }

                    dst_row[c] = acc;
                    ++updated;
                }
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_neighbor_prefix(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    int updated = 0;

    for (int br = 0; br < rows; br += 4) {
        int r_limit = br + 4;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_limit = bc + 4;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r < r_limit; ++r) {
                const int *src_row = src + r * src_stride;
                int *dst_row = dst + r * dst_stride;

                if (r > 0 && r + 1 < rows) {
                    const int *src_up = src + (r - 1) * src_stride;
                    const int *src_down = src + (r + 1) * src_stride;
                    const int *dst_up = dst + (r - 1) * dst_stride;

                    int interior_start = bc;
                    if (interior_start < 1) {
                        interior_start = 1;
                    }
                    int interior_end = c_limit;
                    if (interior_end > cols - 1) {
                        interior_end = cols - 1;
                    }

                    for (int c = bc; c < interior_start; ++c) {
                        int nsum = src_row[c] + src_up[c] + src_down[c];
                        if (c > 0) {
                            nsum += src_row[c - 1];
                        }
                        if (c + 1 < cols) {
                            nsum += src_row[c + 1];
                        }

                        int acc = nsum + dst_up[c];
                        if (c > 0) {
                            acc += dst_row[c - 1] - dst_up[c - 1];
                        }

                        dst_row[c] = acc;
                        ++updated;
                    }

                    if (interior_start < interior_end) {
                        const int c = interior_start;
                        const size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(src_up + c), vl);
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(src_down + c), vl);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c - 1), vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c + 1), vl);

                        vint32m1_t vnsum = __riscv_vadd_vv_i32m1(vcur, vup, vl);
                        vnsum = __riscv_vadd_vv_i32m1(vnsum, vdown, vl);
                        vnsum = __riscv_vadd_vv_i32m1(vnsum, vleft, vl);
                        vnsum = __riscv_vadd_vv_i32m1(vnsum, vright, vl);

                        vint32m1_t vdstup = __riscv_vle32_v_i32m1((const int32_t *)(dst_up + c), vl);
                        const int prev_up = dst_up[c - 1];
                        vint32m1_t vdstup_shift = __riscv_vslide1up_vx_i32m1(vdstup, prev_up, vl);

                        vint32m1_t vdelta = __riscv_vadd_vv_i32m1(vnsum, vdstup, vl);
                        vdelta = __riscv_vsub_vv_i32m1(vdelta, vdstup_shift, vl);

                        vint32m1_t vps = vdelta;
                        vint32m1_t sh1 = __riscv_vslide1up_vx_i32m1(vps, 0, vl);
                        vps = __riscv_vadd_vv_i32m1(vps, sh1, vl);
                        vint32m1_t sh2 = __riscv_vslide1up_vx_i32m1(vps, 0, vl);
                        sh2 = __riscv_vslide1up_vx_i32m1(sh2, 0, vl);
                        vps = __riscv_vadd_vv_i32m1(vps, sh2, vl);

                        const int left_acc = dst_row[c - 1];
                        vint32m1_t vacc = __riscv_vadd_vx_i32m1(vps, left_acc, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vacc, vl);

                        updated += (int)vl;
                    }

                    int tail_start = interior_end;
                    if (tail_start < interior_start) {
                        tail_start = interior_start;
                    }
                    for (int c = tail_start; c < c_limit; ++c) {
                        int nsum = src_row[c] + src_up[c] + src_down[c];
                        if (c > 0) {
                            nsum += src_row[c - 1];
                        }
                        if (c + 1 < cols) {
                            nsum += src_row[c + 1];
                        }

                        int acc = nsum + dst_up[c];
                        if (c > 0) {
                            acc += dst_row[c - 1] - dst_up[c - 1];
                        }

                        dst_row[c] = acc;
                        ++updated;
                    }
                } else {
                    for (int c = bc; c < c_limit; ++c) {
                        int nsum = src_row[c];
                        if (r > 0) {
                            nsum += src[(r - 1) * src_stride + c];
                        }
                        if (c > 0) {
                            nsum += src_row[c - 1];
                        }
                        if (r + 1 < rows) {
                            nsum += src[(r + 1) * src_stride + c];
                        }
                        if (c + 1 < cols) {
                            nsum += src_row[c + 1];
                        }

                        int acc = nsum;
                        if (r > 0) {
                            acc += dst[(r - 1) * dst_stride + c];
                        }
                        if (c > 0) {
                            acc += dst_row[c - 1];
                        }
                        if (r > 0 && c > 0) {
                            acc -= dst[(r - 1) * dst_stride + (c - 1)];
                        }

                        dst_row[c] = acc;
                        ++updated;
                    }
                }
            }
        }
    }

    return updated;
}
