/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2486
 * Dataset record id: teacher::codenet_5a01bc1cb066d94f_variant_b::grounded_direct_v1
 * sample_id: codenet_5a01bc1cb066d94f_variant_b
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
int min_neighbor_path_cost(const int *matrix, int rows, int cols, int *buffer_a, int *buffer_b) {
    if (!matrix || !buffer_a || !buffer_b || rows <= 0 || cols <= 0) {
        return 0;
    }

    int *prev = buffer_a;
    int *curr = buffer_b;

    for (int j = 0; j < cols; ++j) {
        int idx = j;
        int local_sum = matrix[idx];
        if (j > 0) {
            local_sum += matrix[idx - 1];
        }
        if (j + 1 < cols) {
            local_sum += matrix[idx + 1];
        }
        if (rows > 1) {
            local_sum += matrix[idx + cols];
        }
        prev[j] = local_sum;
    }

    for (int i = 1; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            int local_sum = matrix[idx];

            if (j > 0) {
                local_sum += matrix[idx - 1];
            }
            if (j + 1 < cols) {
                local_sum += matrix[idx + 1];
            }
            local_sum += matrix[idx - cols];
            if (i + 1 < rows) {
                local_sum += matrix[idx + cols];
            }

            int best_prev = prev[j];
            if (j > 0 && prev[j - 1] < best_prev) {
                best_prev = prev[j - 1];
            }
            if (j + 1 < cols && prev[j + 1] < best_prev) {
                best_prev = prev[j + 1];
            }

            curr[j] = best_prev + local_sum;
        }

        int *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    int best = prev[0];
    for (int j = 1; j < cols; ++j) {
        if (prev[j] < best) {
            best = prev[j];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_neighbor_path_cost(const int *matrix, int rows, int cols, int *buffer_a, int *buffer_b)
{
    if (!matrix || !buffer_a || !buffer_b || rows <= 0 || cols <= 0) {
        return 0;
    }

    const int32_t *m = (const int32_t *)matrix;
    int *prev = buffer_a;
    int *curr = buffer_b;

    if (cols == 1) {
        int v0 = m[0];
        if (rows > 1) {
            v0 += m[cols];
        }
        prev[0] = v0;
    } else {
        {
            int local0 = m[0] + m[1];
            if (rows > 1) {
                local0 += m[cols];
            }
            prev[0] = local0;
        }

        {
            int j_last = cols - 1;
            int local_last = m[j_last] + m[j_last - 1];
            if (rows > 1) {
                local_last += m[j_last + cols];
            }
            prev[j_last] = local_last;
        }

        size_t remaining = (size_t)(cols - 2);
        int j = 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            const int32_t *base = m + j;
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(base, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

            if (rows > 1) {
                vint32m1_t vdown = __riscv_vle32_v_i32m1(base + cols, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(prev + j), vsum, vl);
            j += (int)vl;
            remaining -= vl;
        }
    }

    for (int i = 1; i < rows; ++i) {
        const int32_t *row = m + (size_t)i * (size_t)cols;
        const int32_t *up = row - cols;
        const int32_t *down = (i + 1 < rows) ? (row + cols) : (const int32_t *)0;

        if (cols == 1) {
            int local = row[0] + up[0];
            if (down) {
                local += down[0];
            }
            curr[0] = prev[0] + local;
        } else {
            int best0 = prev[0];
            if (prev[1] < best0) {
                best0 = prev[1];
            }
            int local0 = row[0] + row[1] + up[0];
            if (down) {
                local0 += down[0];
            }
            curr[0] = best0 + local0;

            int j_last = cols - 1;
            int best_last = prev[j_last];
            if (prev[j_last - 1] < best_last) {
                best_last = prev[j_last - 1];
            }
            int local_last = row[j_last] + row[j_last - 1] + up[j_last];
            if (down) {
                local_last += down[j_last];
            }
            curr[j_last] = best_last + local_last;

            size_t remaining = (size_t)(cols - 2);
            int j = 1;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);

                vint32m1_t vpm1 = __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 1), vl);
                vint32m1_t vp0 = __riscv_vle32_v_i32m1((const int32_t *)(prev + j), vl);
                vint32m1_t vp1 = __riscv_vle32_v_i32m1((const int32_t *)(prev + j + 1), vl);
                vint32m1_t vbest = __riscv_vmin_vv_i32m1(vp0, vpm1, vl);
                vbest = __riscv_vmin_vv_i32m1(vbest, vp1, vl);

                const int32_t *base = row + j;
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(base, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(base - cols, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);

                if (down) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(base + cols, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }

                vint32m1_t vres = __riscv_vadd_vv_i32m1(vbest, vsum, vl);
                __riscv_vse32_v_i32m1((int32_t *)(curr + j), vres, vl);

                j += (int)vl;
                remaining -= vl;
            }
        }

        {
            int *tmp = prev;
            prev = curr;
            curr = tmp;
        }
    }

    int best = prev[0];
    for (int j = 1; j < cols; ++j) {
        if (prev[j] < best) {
            best = prev[j];
        }
    }

    return best;
}
