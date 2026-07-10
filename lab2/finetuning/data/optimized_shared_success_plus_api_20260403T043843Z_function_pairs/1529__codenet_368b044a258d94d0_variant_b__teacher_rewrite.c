/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1529
 * Dataset record id: teacher::codenet_368b044a258d94d0_variant_b::grounded_direct_v1
 * sample_id: codenet_368b044a258d94d0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void block_average_3x3(const float *src, float *dst, int rows, int cols, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;

    if (block_h <= 0) block_h = 1;
    if (block_w <= 0) block_w = 1;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            for (int c = 0; c < cols; ++c) {
                dst[base + c] = src[base + c];
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
    }

    for (int r = 1; r < rows - 1; ++r) {
        int base = r * cols;
        dst[base] = src[base];
        dst[base + cols - 1] = src[base + cols - 1];
    }

    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                int row = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row + c;
                    float sum =
                        src[idx - cols - 1] + src[idx - cols] + src[idx - cols + 1] +
                        src[idx - 1]        + src[idx]        + src[idx + 1] +
                        src[idx + cols - 1] + src[idx + cols] + src[idx + cols + 1];
                    dst[idx] = sum * (1.0f / 9.0f);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_average_3x3(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0) return;

    if (block_h <= 0) block_h = 1;
    if (block_w <= 0) block_w = 1;

    if (src == dst) {
        if (rows < 3 || cols < 3) {
            for (int r = 0; r < rows; ++r) {
                int base = r * cols;
                for (int c = 0; c < cols; ++c) {
                    dst[base + c] = src[base + c];
                }
            }
            return;
        }

        for (int c = 0; c < cols; ++c) {
            dst[c] = src[c];
            dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
        }

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            dst[base] = src[base];
            dst[base + cols - 1] = src[base + cols - 1];
        }

        for (int br = 1; br < rows - 1; br += block_h) {
            int r_end = br + block_h;
            if (r_end > rows - 1) r_end = rows - 1;

            for (int bc = 1; bc < cols - 1; bc += block_w) {
                int c_end = bc + block_w;
                if (c_end > cols - 1) c_end = cols - 1;

                for (int r = br; r < r_end; ++r) {
                    int row = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        int idx = row + c;
                        float sum =
                            src[idx - cols - 1] + src[idx - cols] + src[idx - cols + 1] +
                            src[idx - 1]        + src[idx]        + src[idx + 1] +
                            src[idx + cols - 1] + src[idx + cols] + src[idx + cols + 1];
                        dst[idx] = sum * (1.0f / 9.0f);
                    }
                }
            }
        }
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src + base + c, vl);
                __riscv_vse32_v_f32m1(dst + base + c, v, vl);
                c += (int)vl;
            }
        }
        return;
    }

    {
        int c = 0;
        int top_base = 0;
        int bot_base = (rows - 1) * cols;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vt = __riscv_vle32_v_f32m1(src + top_base + c, vl);
            vfloat32m1_t vb = __riscv_vle32_v_f32m1(src + bot_base + c, vl);
            __riscv_vse32_v_f32m1(dst + top_base + c, vt, vl);
            __riscv_vse32_v_f32m1(dst + bot_base + c, vb, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int base = r * cols;
        dst[base] = src[base];
        dst[base + cols - 1] = src[base + cols - 1];
    }

    const float inv9 = 1.0f / 9.0f;

    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                int row = r * cols;
                const float *src_row = src + row;
                float *dst_row = dst + row;
                const float *trow = src_row - cols;
                const float *brow = src_row + cols;
                int c = bc;

                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    const float *t = trow + c;
                    const float *m = src_row + c;
                    const float *b = brow + c;

                    vfloat32m1_t s = __riscv_vle32_v_f32m1(t - 1, vl);
                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(t, vl), vl);
                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(t + 1, vl), vl);

                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(m - 1, vl), vl);
                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(m, vl), vl);
                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(m + 1, vl), vl);

                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(b - 1, vl), vl);
                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(b, vl), vl);
                    s = __riscv_vfadd_vv_f32m1(s, __riscv_vle32_v_f32m1(b + 1, vl), vl);

                    vfloat32m1_t outv = __riscv_vfmul_vf_f32m1(s, inv9, vl);
                    __riscv_vse32_v_f32m1(dst_row + c, outv, vl);

                    c += (int)vl;
                }
            }
        }
    }
}
