/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1741
 * Dataset record id: teacher::codenet_3e606b4ef08c6dbc_variant_b::grounded_direct_v1
 * sample_id: codenet_3e606b4ef08c6dbc_variant_b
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
void accumulate_tiled_neighbors(const int *src, int rows, int cols, int tile, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 1;
    }

    int k = 0;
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
                int row_base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row_base + c;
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

                    dst[idx] = sum + k;
                    ++k;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_tiled_neighbors(const int *src, int rows, int cols, int tile, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 1;
    }

    int k = 0;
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
                int row_base = r * cols;
                const int has_up = (r > 0);
                const int has_down = (r + 1 < rows);
                int c = bc;

                while (c < c_end && (c == 0 || c == cols - 1)) {
                    int idx = row_base + c;
                    int sum = src[idx];
                    if (has_up) {
                        sum += src[idx - cols];
                    }
                    if (has_down) {
                        sum += src[idx + cols];
                    }
                    if (c > 0) {
                        sum += src[idx - 1];
                    }
                    if (c + 1 < cols) {
                        sum += src[idx + 1];
                    }
                    dst[idx] = sum + k;
                    ++k;
                    ++c;
                }

                int vec_end = c_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                while (c < vec_end) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(vec_end - c));
                    int idx = row_base + c;

                    vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(src + idx), vl);

                    if (has_up) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(src + idx - cols), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    }
                    if (has_down) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(src + idx + cols), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    }

                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(src + idx - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(src + idx + 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                    vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
                    vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
                    vint32m1_t vk = __riscv_vadd_vx_i32m1(vid_i, k, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vk, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + idx), vsum, vl);

                    k += (int)vl;
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int idx = row_base + c;
                    int sum = src[idx];
                    if (has_up) {
                        sum += src[idx - cols];
                    }
                    if (has_down) {
                        sum += src[idx + cols];
                    }
                    if (c > 0) {
                        sum += src[idx - 1];
                    }
                    if (c + 1 < cols) {
                        sum += src[idx + 1];
                    }
                    dst[idx] = sum + k;
                    ++k;
                }
            }
        }
    }
}
