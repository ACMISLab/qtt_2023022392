/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2134
 * Dataset record id: teacher::codenet_4d56c03460a51e4e_variant_b::grounded_direct_v1
 * sample_id: codenet_4d56c03460a51e4e_variant_b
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
int count_balanced_tiles(const int *matrix, int rows, int cols, int stride, int tile_h, int tile_w)
{
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    int valid = 0;
    for (int r = 0; r + tile_h <= rows; r += tile_h) {
        for (int c = 0; c + tile_w <= cols; c += tile_w) {
            long long acc = 0;
            for (int tr = 0; tr < tile_h; ++tr) {
                const int *row_ptr = matrix + (r + tr) * stride + c;
                for (int tc = 0; tc < tile_w; ++tc) {
                    acc += row_ptr[tc];
                }
            }

            int divisible = 1;
            for (int d = 1; d <= 12; ++d) {
                if (acc % d != 0) {
                    divisible = 0;
                    break;
                }
            }

            if (divisible) {
                ++valid;
            }
        }
    }

    return valid;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_balanced_tiles(const int *matrix, int rows, int cols, int stride, int tile_h, int tile_w)
{
    if (!matrix || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    const int tiles_r = rows / tile_h;
    const int tiles_c = cols / tile_w;
    if (tiles_r <= 0 || tiles_c <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int valid = 0;
    for (int tr0 = 0; tr0 < tiles_r; ++tr0) {
        const int r = tr0 * tile_h;
        for (int tc0 = 0; tc0 < tiles_c; ++tc0) {
            const int c = tc0 * tile_w;

            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
            for (int tr = 0; tr < tile_h; ++tr) {
                const int *row_ptr = matrix + (r + tr) * stride + c;
                for (int tc = 0; tc < tile_w;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(tile_w - tc));
                    vint32m1_t v32 = __riscv_vle32_v_i32m1(row_ptr + tc, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(v32, 0, vl), vl);
                    tc += (int)vl;
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
            long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

            if (acc % 27720LL == 0) {
                ++valid;
            }
        }
    }

    return valid;
}
