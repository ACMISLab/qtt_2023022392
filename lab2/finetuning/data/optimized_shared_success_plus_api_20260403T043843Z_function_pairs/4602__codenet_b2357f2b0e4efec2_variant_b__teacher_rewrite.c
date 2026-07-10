/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4602
 * Dataset record id: teacher::codenet_b2357f2b0e4efec2_variant_b::grounded_direct_v1
 * sample_id: codenet_b2357f2b0e4efec2_variant_b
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
int compute_block_deviation_map(int rows, int cols, const int mat[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int bx = (i / 3) * 3;
            int by = (j / 3) * 3;
            int ex = bx + 3;
            int ey = by + 3;
            if (ex > rows) ex = rows;
            if (ey > cols) ey = cols;

            int sum = 0;
            int cnt = 0;
            for (int x = bx; x < ex; ++x) {
                for (int y = by; y < ey; ++y) {
                    sum += mat[x][y];
                    ++cnt;
                }
            }

            int mean = (cnt > 0) ? (sum / cnt) : 0;
            int deviation = 0;
            for (int x = bx; x < ex; ++x) {
                for (int y = by; y < ey; ++y) {
                    int d = mat[x][y] - mean;
                    if (d < 0) d = -d;
                    deviation += d;
                }
            }

            out[i][j] = deviation;
        }
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_deviation_map(int rows, int cols, const int mat[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int bx = 0; bx < rows; bx += 3) {
        int ex = bx + 3;
        if (ex > rows) ex = rows;

        for (int by = 0; by < cols; by += 3) {
            int ey = by + 3;
            if (ey > cols) ey = cols;

            const int w = ey - by;
            const int h = ex - bx;
            const int cnt = w * h;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int x = bx; x < ex; ++x) {
                int y = by;
                while (y < ey) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(ey - y));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&mat[x][y], vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    y += (int)vl;
                }
            }

            size_t vl1 = __riscv_vsetvl_e32m1(1);
            vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl1);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vacc0, vlmax);
            int32_t red_buf[1];
            __riscv_vse32_v_i32m1(red_buf, vred, vl1);
            const int sum = (int)red_buf[0];

            const int mean = (cnt > 0) ? (sum / cnt) : 0;

            vint32m1_t vdev = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int x = bx; x < ex; ++x) {
                int y = by;
                while (y < ey) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(ey - y));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&mat[x][y], vl);
                    vint32m1_t vdiff = __riscv_vadd_vx_i32m1(v, -mean, vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                    vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                    vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
                    vdev = __riscv_vadd_vv_i32m1(vdev, vabs, vl);
                    y += (int)vl;
                }
            }

            vred = __riscv_vredsum_vs_i32m1_i32m1(vdev, vacc0, vlmax);
            __riscv_vse32_v_i32m1(red_buf, vred, vl1);
            const int deviation = (int)red_buf[0];

            for (int x = bx; x < ex; ++x) {
                int y = by;
                while (y < ey) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(ey - y));
                    vint32m1_t vfill = __riscv_vmv_v_x_i32m1(deviation, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&out[x][y], vfill, vl);
                    y += (int)vl;
                }
            }
        }
    }

    return rows * cols;
}
