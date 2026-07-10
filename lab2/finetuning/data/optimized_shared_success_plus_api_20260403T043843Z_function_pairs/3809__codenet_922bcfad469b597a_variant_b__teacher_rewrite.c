/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3809
 * Dataset record id: teacher::codenet_922bcfad469b597a_variant_b::grounded_direct_v1
 * sample_id: codenet_922bcfad469b597a_variant_b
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
int weighted_vertical_stencil(const int *matrix, int rows, int cols, int *out) {
    if (!matrix || !out || rows < 3 || cols < 3) {
        return 0;
    }

    int checksum = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *top = matrix + (r - 1) * cols;
        const int *mid = matrix + r * cols;
        const int *bot = matrix + (r + 1) * cols;
        int *dst = out + r * cols;

        int col_sum[3];
        col_sum[0] = top[0] + mid[0] + bot[0];
        col_sum[1] = top[1] + mid[1] + bot[1];

        for (int c = 1; c < cols - 1; ++c) {
            col_sum[2] = top[c + 1] + mid[c + 1] + bot[c + 1];
            int v = col_sum[0] + (col_sum[1] << 1) + col_sum[2];
            dst[c] = v;
            checksum += v;

            col_sum[0] = col_sum[1];
            col_sum[1] = col_sum[2];
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_vertical_stencil(const int *matrix, int rows, int cols, int *out) {
    if (!matrix || !out || rows < 3 || cols < 3) {
        return 0;
    }

    int checksum = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    for (int r = 1; r < rows - 1; ++r) {
        const int *top = matrix + (r - 1) * cols;
        const int *mid = matrix + r * cols;
        const int *bot = matrix + (r + 1) * cols;
        int *dst = out + r * cols;

        int c = 1;
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (c < cols - 1) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t top_l = __riscv_vle32_v_i32m1(top + c - 1, vl);
            vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid + c - 1, vl);
            vint32m1_t bot_l = __riscv_vle32_v_i32m1(bot + c - 1, vl);

            vint32m1_t top_m = __riscv_vle32_v_i32m1(top + c, vl);
            vint32m1_t mid_m = __riscv_vle32_v_i32m1(mid + c, vl);
            vint32m1_t bot_m = __riscv_vle32_v_i32m1(bot + c, vl);

            vint32m1_t top_r = __riscv_vle32_v_i32m1(top + c + 1, vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + c + 1, vl);
            vint32m1_t bot_r = __riscv_vle32_v_i32m1(bot + c + 1, vl);

            vint32m1_t col_l = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_l, mid_l, vl), bot_l, vl);
            vint32m1_t col_m = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_m, mid_m, vl), bot_m, vl);
            vint32m1_t col_r = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_r, mid_r, vl), bot_r, vl);

            vint32m1_t weighted_mid = __riscv_vmul_vx_i32m1(col_m, 2, vl);
            vint32m1_t out_v = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(col_l, weighted_mid, vl), col_r, vl);

            __riscv_vse32_v_i32m1(dst + c, out_v, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, out_v, vl);

            c += (int)vl;
        }

        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, zero, vlmax);
        int row_sum = 0;
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(&row_sum, red, vl1);
        checksum += row_sum;
    }

    return checksum;
}
