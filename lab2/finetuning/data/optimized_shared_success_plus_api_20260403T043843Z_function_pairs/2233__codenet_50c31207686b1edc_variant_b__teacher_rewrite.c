/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2233
 * Dataset record id: teacher::codenet_50c31207686b1edc_variant_b::grounded_direct_v1
 * sample_id: codenet_50c31207686b1edc_variant_b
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
int count_neighborhood_matches(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int counter = 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int sum = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + ni * cols;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                }
            }
            if (sum == target) {
                ++counter;
            }
        }
    }

    return counter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_matches(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int counter = 0;

    if (rows <= 2 || cols <= 2) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int sum = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    const int *row_ptr = matrix + ni * cols;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        sum += row_ptr[nj];
                    }
                }
                if (sum == target) {
                    ++counter;
                }
            }
        }
        return counter;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    int chunk = (int)vlmax;
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vsum = vzero;

    for (int j = 0; j < cols; ++j) {
        int sum_top = 0;
        for (int di = 0; di <= 1; ++di) {
            int ni = di;
            const int *row_ptr = matrix + ni * cols;
            for (int dj = -1; dj <= 1; ++dj) {
                int nj = j + dj;
                if (nj < 0 || nj >= cols) {
                    continue;
                }
                sum_top += row_ptr[nj];
            }
        }
        if (sum_top == target) {
            ++counter;
        }

        int sum_bottom = 0;
        for (int di = -1; di <= 0; ++di) {
            int ni = (rows - 1) + di;
            const int *row_ptr = matrix + ni * cols;
            for (int dj = -1; dj <= 1; ++dj) {
                int nj = j + dj;
                if (nj < 0 || nj >= cols) {
                    continue;
                }
                sum_bottom += row_ptr[nj];
            }
        }
        if (sum_bottom == target) {
            ++counter;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        int sum_left = 0;
        for (int di = -1; di <= 1; ++di) {
            int ni = i + di;
            const int *row_ptr = matrix + ni * cols;
            for (int dj = 0; dj <= 1; ++dj) {
                sum_left += row_ptr[dj];
            }
        }
        if (sum_left == target) {
            ++counter;
        }

        const int32_t *row0 = (const int32_t *)&matrix[(i - 1) * cols];
        const int32_t *row1 = (const int32_t *)&matrix[i * cols];
        const int32_t *row2 = (const int32_t *)&matrix[(i + 1) * cols];

        for (int j = 1; j <= cols - 2; j += chunk) {
            int remaining = cols - 1 - j;
            size_t len = (size_t)((remaining < chunk) ? remaining : chunk);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)len, vlmax);

            vint32m1_t r0l = __riscv_vle32_v_i32m1_m(m, row0 + (j - 1), vlmax);
            vint32m1_t r0c = __riscv_vle32_v_i32m1_m(m, row0 + j, vlmax);
            vint32m1_t r0r = __riscv_vle32_v_i32m1_m(m, row0 + (j + 1), vlmax);
            vint32m1_t r1l = __riscv_vle32_v_i32m1_m(m, row1 + (j - 1), vlmax);
            vint32m1_t r1c = __riscv_vle32_v_i32m1_m(m, row1 + j, vlmax);
            vint32m1_t r1r = __riscv_vle32_v_i32m1_m(m, row1 + (j + 1), vlmax);
            vint32m1_t r2l = __riscv_vle32_v_i32m1_m(m, row2 + (j - 1), vlmax);
            vint32m1_t r2c = __riscv_vle32_v_i32m1_m(m, row2 + j, vlmax);
            vint32m1_t r2r = __riscv_vle32_v_i32m1_m(m, row2 + (j + 1), vlmax);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(r0l, r0c, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, r0r, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, r1l, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, r1c, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, r1r, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, r2l, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, r2c, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, r2r, vlmax);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sumv, target, vlmax);
            meq = __riscv_vmand_mm_b32(meq, m, vlmax);

            vint32m1_t vcount = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcount, vlmax);
        }

        int sum_right = 0;
        for (int di = -1; di <= 1; ++di) {
            int ni = i + di;
            const int *row_ptr = matrix + ni * cols;
            for (int dj = -1; dj <= 0; ++dj) {
                sum_right += row_ptr[(cols - 1) + dj];
            }
        }
        if (sum_right == target) {
            ++counter;
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    counter += __riscv_vmv_x_s_i32m1_i32(vred);

    return counter;
}
