/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4578
 * Dataset record id: teacher::codenet_b0fa7cc6193435d8_variant_b::grounded_direct_v1
 * sample_id: codenet_b0fa7cc6193435d8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void smooth_matrix_blocked(const int *src, int *dst, int rows, int cols) {
    int r, c, br, bc, rr, cc;
    const int block = 16;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (c = 0; c < cols; ++c) {
            dst[row_off + c] = src[row_off + c];
        }
    }

    for (br = 1; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }
        for (bc = 1; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (rr = br; rr < r_end; ++rr) {
                int up = (rr - 1) * cols;
                int mid = rr * cols;
                int down = (rr + 1) * cols;
                for (cc = bc; cc < c_end; ++cc) {
                    int sum =
                        src[up + cc - 1] + src[up + cc] + src[up + cc + 1] +
                        src[mid + cc - 1] + src[mid + cc] + src[mid + cc + 1] +
                        src[down + cc - 1] + src[down + cc] + src[down + cc + 1];
                    dst[mid + cc] = sum / 9;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_blocked(const int *src, int *dst, int rows, int cols)
{
    int r, c, br, bc, rr, cc;
    const int block = 16;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_off = r * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + row_off + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + row_off + c), v, vl);
            c += (int)vl;
        }
    }

    for (br = 1; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (bc = 1; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (rr = br; rr < r_end; ++rr) {
                int up = (rr - 1) * cols;
                int mid = rr * cols;
                int down = (rr + 1) * cols;

                cc = bc;
                while (cc < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - cc));

                    vint32m1_t up_l = __riscv_vle32_v_i32m1((const int32_t *)(src + up + cc - 1), vl);
                    vint32m1_t up_m = __riscv_vle32_v_i32m1((const int32_t *)(src + up + cc), vl);
                    vint32m1_t up_r = __riscv_vle32_v_i32m1((const int32_t *)(src + up + cc + 1), vl);

                    vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)(src + mid + cc - 1), vl);
                    vint32m1_t mid_m = __riscv_vle32_v_i32m1((const int32_t *)(src + mid + cc), vl);
                    vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)(src + mid + cc + 1), vl);

                    vint32m1_t down_l = __riscv_vle32_v_i32m1((const int32_t *)(src + down + cc - 1), vl);
                    vint32m1_t down_m = __riscv_vle32_v_i32m1((const int32_t *)(src + down + cc), vl);
                    vint32m1_t down_r = __riscv_vle32_v_i32m1((const int32_t *)(src + down + cc + 1), vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_m, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, down_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, down_m, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, down_r, vl);

                    vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 9, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + mid + cc), avg, vl);

                    cc += (int)vl;
                }
            }
        }
    }
}
