/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0369
 * Dataset record id: teacher::codenet_055d1746c00ff432_variant_b::grounded_direct_v1
 * sample_id: codenet_055d1746c00ff432_variant_b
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
int diffuse_grid_scores(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int block_size) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            drow[c] = 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            const int *base = src + (r - 1) * src_stride + (c - 1);
            for (int dr = 0; dr < 3; ++dr) {
                const int *prow = base + dr * src_stride;
                for (int dc = 0; dc < 3; ++dc) {
                    sum += prow[dc];
                }
            }
            dst[r * dst_stride + c] = sum;
        }
    }

    if (block_size < 1) {
        block_size = 1;
    }

    int total_block_score = 0;
    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            long long acc = 0;
            int count = 0;
            for (int r = br; r < r_end; ++r) {
                int *drow = dst + r * dst_stride;
                for (int c = bc; c < c_end; ++c) {
                    acc += drow[c];
                    ++count;
                }
            }

            int block_avg = count > 0 ? (int)(acc / count) : 0;
            total_block_score += block_avg;

            for (int r = br; r < r_end; ++r) {
                int *drow = dst + r * dst_stride;
                for (int c = bc; c < c_end; ++c) {
                    drow[c] = (drow[c] + block_avg) / 2;
                }
            }
        }
    }

    return total_block_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int diffuse_grid_scores(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int block_size)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int *top = src + (r - 1) * src_stride + c;
            const int *mid = src + r * src_stride + c;
            const int *bot = src + (r + 1) * src_stride + c;

            vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(top - 1), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)top, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(top + 1), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid - 1), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)mid, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(bot - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)bot, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(bot + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), sum, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }
    }

    if (block_size < 1) {
        block_size = 1;
    }

    int total_block_score = 0;
    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            long long acc = 0;
            const int block_w = c_end - bc;
            const int block_h = r_end - br;
            int count = block_w * block_h;
            for (int r = br; r < r_end; ++r) {
                int *drow = dst + r * dst_stride + bc;
                int c2 = 0;
                while (c2 < block_w) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(block_w - c2));
                    vint32mf2_t vrow32 = __riscv_vle32_v_i32mf2((const int32_t *)(drow + c2), vl);
                    vint64m1_t vrow64 = __riscv_vsext_vf2_i64m1(vrow32, vl);
                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vrow64, vzero, vl);
                    int64_t tmp[1];
                    __riscv_vse64_v_i64m1(tmp, vred, 1);
                    acc += (long long)tmp[0];
                    c2 += (int)vl;
                }
            }

            int block_avg = count > 0 ? (int)(acc / count) : 0;
            total_block_score += block_avg;

            for (int r = br; r < r_end; ++r) {
                int *drow = dst + r * dst_stride + bc;
                int c2 = 0;
                while (c2 < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c2));
                    vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(drow + c2), vl);
                    vrow = __riscv_vadd_vx_i32m1(vrow, block_avg, vl);
                    vrow = __riscv_vdiv_vx_i32m1(vrow, 2, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(drow + c2), vrow, vl);
                    c2 += (int)vl;
                }
            }
        }
    }

    return total_block_score;
}
