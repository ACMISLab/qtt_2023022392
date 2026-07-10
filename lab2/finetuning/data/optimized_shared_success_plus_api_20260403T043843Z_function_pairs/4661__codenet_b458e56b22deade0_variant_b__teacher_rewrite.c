/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4661
 * Dataset record id: teacher::codenet_b458e56b22deade0_variant_b::grounded_direct_v1
 * sample_id: codenet_b458e56b22deade0_variant_b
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
int prime_stride_block_sum(int rows, int cols, const int src[rows][cols], int max_step, int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int updates = 0;
    const int block = 4;

    if (max_step < 2) {
        for (int br = 0; br < rows; br += block) {
            int r_end = br + block;
            if (r_end > rows) r_end = rows;
            for (int bc = 0; bc < cols; bc += block) {
                int c_end = bc + block;
                if (c_end > cols) c_end = cols;
                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        dst[r][c] = src[r][c];
                        ++updates;
                    }
                }
            }
        }
        return updates;
    }

    unsigned char composite[max_step + 1];
    for (int i = 0; i <= max_step; ++i) {
        composite[i] = 0;
    }
    composite[1] = 1;

    for (int i = 2; i * i <= max_step; ++i) {
        if (!composite[i]) {
            for (int j = i * i; j <= max_step; j += i) {
                composite[j] = 1;
            }
        }
    }

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) r_end = rows;
        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) c_end = cols;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = src[r][c];
                    for (int step = 2; step <= max_step; ++step) {
                        if (!composite[step]) {
                            int up = r - step;
                            int down = r + step;
                            int left = c - step;
                            int right = c + step;

                            if (up >= 0) sum += src[up][c];
                            if (down < rows) sum += src[down][c];
                            if (left >= 0) sum += src[r][left];
                            if (right < cols) sum += src[r][right];
                        }
                    }
                    dst[r][c] = sum;
                    ++updates;
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_block_sum(int rows, int cols, const int src[rows][cols], int max_step, int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int updates = 0;

    if (max_step < 2) {
        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(&src[r][c], vl);
                __riscv_vse32_v_i32m1(&dst[r][c], v, vl);
                c += (int)vl;
                updates += (int)vl;
            }
        }
        return updates;
    }

    unsigned char composite[max_step + 1];
    for (int i = 0; i <= max_step; ++i) {
        composite[i] = 0;
    }
    composite[1] = 1;

    for (int i = 2; i * i <= max_step; ++i) {
        if (!composite[i]) {
            for (int j = i * i; j <= max_step; j += i) {
                composite[j] = 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int left_bound = max_step;
        if (left_bound > cols) {
            left_bound = cols;
        }
        int right_bound = cols - max_step;
        if (right_bound < left_bound) {
            right_bound = left_bound;
        }

        int c = 0;
        for (; c < left_bound; ++c) {
            int sum = src[r][c];
            for (int step = 2; step <= max_step; ++step) {
                if (!composite[step]) {
                    int up = r - step;
                    int down = r + step;
                    int left = c - step;
                    int right = c + step;

                    if (up >= 0) sum += src[up][c];
                    if (down < rows) sum += src[down][c];
                    if (left >= 0) sum += src[r][left];
                    if (right < cols) sum += src[r][right];
                }
            }
            dst[r][c] = sum;
            ++updates;
        }

        while (c < right_bound) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(right_bound - c));
            vint32m1_t sumv = __riscv_vle32_v_i32m1(&src[r][c], vl);

            for (int step = 2; step <= max_step; ++step) {
                if (!composite[step]) {
                    int up = r - step;
                    int down = r + step;

                    if (up >= 0) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1(&src[up][c], vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, vup, vl);
                    }
                    if (down < rows) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1(&src[down][c], vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, vdown, vl);
                    }

                    vint32m1_t vleft = __riscv_vle32_v_i32m1(&src[r][c - step], vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, vleft, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(&src[r][c + step], vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, vright, vl);
                }
            }

            __riscv_vse32_v_i32m1(&dst[r][c], sumv, vl);
            c += (int)vl;
            updates += (int)vl;
        }

        for (; c < cols; ++c) {
            int sum = src[r][c];
            for (int step = 2; step <= max_step; ++step) {
                if (!composite[step]) {
                    int up = r - step;
                    int down = r + step;
                    int left = c - step;
                    int right = c + step;

                    if (up >= 0) sum += src[up][c];
                    if (down < rows) sum += src[down][c];
                    if (left >= 0) sum += src[r][left];
                    if (right < cols) sum += src[r][right];
                }
            }
            dst[r][c] = sum;
            ++updates;
        }
    }

    return updates;
}
