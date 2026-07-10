/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2461
 * Dataset record id: teacher::codenet_59522fdf3fc0bab6_variant_b::grounded_direct_v1
 * sample_id: codenet_59522fdf3fc0bab6_variant_b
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
int build_multiplicative_neighborhood_map(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    int updates = 0;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            dst[base + c] = 0;
        }
    }

    for (int br = 1; br < rows; ++br) {
        for (int bc = 1; bc < cols; ++bc) {
            int weight = src[br * src_stride + bc];
            if (weight == 0) {
                continue;
            }

            for (int r = br * 2; r < rows; r += br) {
                int row_base = r * dst_stride;
                for (int c = bc * 2; c < cols; c += bc) {
                    dst[row_base + c] += weight;
                    updates += 1;

                    int side = weight / 4;
                    if (side != 0) {
                        if (r > 0) {
                            dst[(r - 1) * dst_stride + c] += side;
                        }
                        if (r + 1 < rows) {
                            dst[(r + 1) * dst_stride + c] += side;
                        }
                        if (c > 0) {
                            dst[row_base + c - 1] += side;
                        }
                        if (c + 1 < cols) {
                            dst[row_base + c + 1] += side;
                        }
                    }
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_multiplicative_neighborhood_map(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    int updates = 0;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(drow + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int br = 1; br < rows; ++br) {
        for (int bc = 1; bc < cols; ++bc) {
            int weight = src[br * src_stride + bc];
            if (weight == 0) {
                continue;
            }

            int side = weight / 4;

            if (bc == 1) {
                for (int r = br * 2; r < rows; r += br) {
                    int *row = dst + r * dst_stride;

                    if (cols > 2) {
                        int c = 2;
                        while (c < cols) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                            vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);
                            v = __riscv_vadd_vx_i32m1(v, weight, vl);
                            __riscv_vse32_v_i32m1(row + c, v, vl);
                            c += (int)vl;
                        }
                        updates += (cols - 2);

                        if (side != 0) {
                            if (r > 0) {
                                int *up = dst + (r - 1) * dst_stride;
                                int uc = 2;
                                while (uc < cols) {
                                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - uc));
                                    vint32m1_t vup = __riscv_vle32_v_i32m1(up + uc, vl);
                                    vup = __riscv_vadd_vx_i32m1(vup, side, vl);
                                    __riscv_vse32_v_i32m1(up + uc, vup, vl);
                                    uc += (int)vl;
                                }
                            }

                            if (r + 1 < rows) {
                                int *down = dst + (r + 1) * dst_stride;
                                int dc = 2;
                                while (dc < cols) {
                                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - dc));
                                    vint32m1_t vdown = __riscv_vle32_v_i32m1(down + dc, vl);
                                    vdown = __riscv_vadd_vx_i32m1(vdown, side, vl);
                                    __riscv_vse32_v_i32m1(down + dc, vdown, vl);
                                    dc += (int)vl;
                                }
                            }

                            int lc = 1;
                            int l_end = cols - 1;
                            while (lc < l_end) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(l_end - lc));
                                vint32m1_t vlft = __riscv_vle32_v_i32m1(row + lc, vl);
                                vlft = __riscv_vadd_vx_i32m1(vlft, side, vl);
                                __riscv_vse32_v_i32m1(row + lc, vlft, vl);
                                lc += (int)vl;
                            }

                            if (cols > 3) {
                                int rc = 3;
                                while (rc < cols) {
                                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - rc));
                                    vint32m1_t vrgt = __riscv_vle32_v_i32m1(row + rc, vl);
                                    vrgt = __riscv_vadd_vx_i32m1(vrgt, side, vl);
                                    __riscv_vse32_v_i32m1(row + rc, vrgt, vl);
                                    rc += (int)vl;
                                }
                            }
                        }
                    }
                }
                continue;
            }

            for (int r = br * 2; r < rows; r += br) {
                int *row = dst + r * dst_stride;
                ptrdiff_t stride = (ptrdiff_t)bc * (ptrdiff_t)sizeof(dst[0]);
                int c = bc * 2;
                while (c < cols) {
                    int remaining = (cols - c + bc - 1) / bc;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(row + c), stride, vl);
                    v = __riscv_vadd_vx_i32m1(v, weight, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)(row + c), stride, v, vl);
                    updates += (int)vl;

                    if (side != 0) {
                        int *up = dst + (r - 1) * dst_stride;
                        vint32m1_t vup = __riscv_vlse32_v_i32m1((const int32_t *)(up + c), stride, vl);
                        vup = __riscv_vadd_vx_i32m1(vup, side, vl);
                        __riscv_vsse32_v_i32m1((int32_t *)(up + c), stride, vup, vl);

                        if (r + 1 < rows) {
                            int *down = dst + (r + 1) * dst_stride;
                            vint32m1_t vdn = __riscv_vlse32_v_i32m1((const int32_t *)(down + c), stride, vl);
                            vdn = __riscv_vadd_vx_i32m1(vdn, side, vl);
                            __riscv_vsse32_v_i32m1((int32_t *)(down + c), stride, vdn, vl);
                        }

                        vint32m1_t vlft = __riscv_vlse32_v_i32m1((const int32_t *)(row + c - 1), stride, vl);
                        vlft = __riscv_vadd_vx_i32m1(vlft, side, vl);
                        __riscv_vsse32_v_i32m1((int32_t *)(row + c - 1), stride, vlft, vl);

                        size_t vlr = vl;
                        int c_last = c + (int)(vl - 1) * bc;
                        if (c_last + 1 >= cols) {
                            vlr = vl - 1;
                        }
                        if (vlr) {
                            vint32m1_t vrgt = __riscv_vlse32_v_i32m1((const int32_t *)(row + c + 1), stride, vlr);
                            vrgt = __riscv_vadd_vx_i32m1(vrgt, side, vlr);
                            __riscv_vsse32_v_i32m1((int32_t *)(row + c + 1), stride, vrgt, vlr);
                        }
                    }

                    c += (int)vl * bc;
                }
            }
        }
    }

    return updates;
}
