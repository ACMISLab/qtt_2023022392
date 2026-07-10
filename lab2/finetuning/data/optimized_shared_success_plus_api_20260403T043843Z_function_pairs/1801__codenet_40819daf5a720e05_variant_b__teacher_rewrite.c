/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1801
 * Dataset record id: teacher::codenet_40819daf5a720e05_variant_b::grounded_direct_v1
 * sample_id: codenet_40819daf5a720e05_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_fp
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
int tiled_neighborhood_accumulate(const float *matrix, int rows, int cols, int tile_h, int tile_w, float *tile_sum) {
    if (matrix == 0 || tile_sum == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return -1;
    }

    int tile_rows = (rows + tile_h - 1) / tile_h;
    int tile_cols = (cols + tile_w - 1) / tile_w;

    if (tile_rows > 512) {
        return -2;
    }

    int front_order[512];
    int back_order[512];
    int front_len = 0;
    int back_len = 0;
    int left = 0;
    int right = tile_rows;

    while (left < right) {
        if ((left & 1) == 0) {
            front_order[front_len++] = left;
        } else {
            back_order[back_len++] = left;
        }
        left++;

        if (left < right) {
            right--;
            if ((right & 1) != 0) {
                front_order[front_len++] = right;
            } else {
                back_order[back_len++] = right;
            }
        }
    }

    while (back_len > 0) {
        front_order[front_len++] = back_order[--back_len];
    }

    int order_idx = 0;
    while (order_idx < front_len) {
        int br = front_order[order_idx++];
        int r0 = br * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) {
            r1 = rows;
        }

        int bc = 0;
        while (bc < tile_cols) {
            int c0 = bc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) {
                c1 = cols;
            }

            float acc = 0.0f;
            int r = r0;
            while (r < r1) {
                int c = c0;
                while (c < c1) {
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    acc += matrix[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    c++;
                }
                r++;
            }

            tile_sum[br * tile_cols + bc] = acc;
            bc++;
        }
    }

    return tile_rows * tile_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighborhood_accumulate(const float *matrix, int rows, int cols, int tile_h, int tile_w, float *tile_sum)
{
    if (matrix == 0 || tile_sum == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return -1;
    }

    int tile_rows = (rows + tile_h - 1) / tile_h;
    int tile_cols = (cols + tile_w - 1) / tile_w;

    if (tile_rows > 512) {
        return -2;
    }

    int front_order[512];
    int back_order[512];
    int front_len = 0;
    int back_len = 0;
    int left = 0;
    int right = tile_rows;

    while (left < right) {
        if ((left & 1) == 0) {
            front_order[front_len++] = left;
        } else {
            back_order[back_len++] = left;
        }
        left++;

        if (left < right) {
            right--;
            if ((right & 1) != 0) {
                front_order[front_len++] = right;
            } else {
                back_order[back_len++] = right;
            }
        }
    }

    while (back_len > 0) {
        front_order[front_len++] = back_order[--back_len];
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    int order_idx = 0;
    while (order_idx < front_len) {
        int br = front_order[order_idx++];
        int r0 = br * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) {
            r1 = rows;
        }

        int bc = 0;
        while (bc < tile_cols) {
            int c0 = bc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) {
                c1 = cols;
            }

            float acc = 0.0f;
            vfloat32m1_t vacc = vzero;
            int r = r0;
            while (r < r1) {
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        const float *rowp = matrix + rr * cols;

                        int start = c0 < 1 ? 1 : c0;
                        int end = c1;
                        if (end > cols - 1) {
                            end = cols - 1;
                        }

                        int c = c0;
                        while (c < start) {
                            if (c - 1 >= 0) {
                                acc += rowp[c - 1];
                            }
                            acc += rowp[c];
                            if (c + 1 < cols) {
                                acc += rowp[c + 1];
                            }
                            c++;
                        }

                        c = start;
                        while (c < end) {
                            size_t chunk = (size_t)(end - c);
                            if (chunk > vlmax) {
                                chunk = vlmax;
                            }
                            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
                            vfloat32m1_t vleft = __riscv_vle32_v_f32m1_m(m, rowp + c - 1, vlmax);
                            vfloat32m1_t vcenter = __riscv_vle32_v_f32m1_m(m, rowp + c, vlmax);
                            vfloat32m1_t vright = __riscv_vle32_v_f32m1_m(m, rowp + c + 1, vlmax);
                            vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vleft, vcenter, vlmax);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vlmax);
                            vsum = __riscv_vmerge_vvm_f32m1(vzero, vsum, m, vlmax);
                            vacc = __riscv_vfadd_vv_f32m1(vacc, vsum, vlmax);
                            c += (int)chunk;
                        }

                        while (c < c1) {
                            if (c - 1 >= 0) {
                                acc += rowp[c - 1];
                            }
                            acc += rowp[c];
                            if (c + 1 < cols) {
                                acc += rowp[c + 1];
                            }
                            c++;
                        }
                    }
                    rr++;
                }
                r++;
            }

            vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            acc += __riscv_vfmv_f_s_f32m1_f32(vred);

            tile_sum[br * tile_cols + bc] = acc;
            bc++;
        }
    }

    return tile_rows * tile_cols;
}
