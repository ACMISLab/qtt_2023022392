/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3832
 * Dataset record id: teacher::codenet_92f1ff061118d277_variant_b::grounded_direct_v1
 * sample_id: codenet_92f1ff061118d277_variant_b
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
int accumulate_trimmed_neighborhood(const int *matrix, int rows, int cols, int *out) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    int bottom = rows - 1;
    while (bottom >= 0) {
        int c = 0;
        while (c < cols && matrix[bottom * cols + c] == 0) {
            c++;
        }
        if (c < cols) {
            break;
        }
        bottom--;
    }

    if (bottom < 0) {
        return 0;
    }

    int right = cols - 1;
    while (right >= 0) {
        int r = 0;
        while (r <= bottom && matrix[r * cols + right] == 0) {
            r++;
        }
        if (r <= bottom) {
            break;
        }
        right--;
    }

    if (right < 0) {
        return 0;
    }

    int r = 0;
    while (r <= bottom) {
        int c = 0;
        while (c <= right) {
            int sum = 0;

            int dr = -1;
            while (dr <= 1) {
                int nr = r + dr;
                if (nr >= 0 && nr <= bottom) {
                    int dc = -1;
                    while (dc <= 1) {
                        int nc = c + dc;
                        if (nc >= 0 && nc <= right) {
                            sum += matrix[nr * cols + nc];
                        }
                        dc++;
                    }
                }
                dr++;
            }

            out[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    return (bottom + 1) * (right + 1);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_trimmed_neighborhood(const int *matrix, int rows, int cols, int *out) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    int bottom = rows - 1;
    while (bottom >= 0) {
        int c = 0;
        while (c < cols && matrix[bottom * cols + c] == 0) {
            c++;
        }
        if (c < cols) {
            break;
        }
        bottom--;
    }

    if (bottom < 0) {
        return 0;
    }

    int right = cols - 1;
    while (right >= 0) {
        int r = 0;
        while (r <= bottom && matrix[r * cols + right] == 0) {
            r++;
        }
        if (r <= bottom) {
            break;
        }
        right--;
    }

    if (right < 0) {
        return 0;
    }

    if (bottom == 0 || right == 0) {
        for (int r = 0; r <= bottom; r++) {
            for (int c = 0; c <= right; c++) {
                int sum = 0;
                for (int dr = -1; dr <= 1; dr++) {
                    int nr = r + dr;
                    if (nr < 0 || nr > bottom) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; dc++) {
                        int nc = c + dc;
                        if (nc < 0 || nc > right) {
                            continue;
                        }
                        sum += matrix[nr * cols + nc];
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return (bottom + 1) * (right + 1);
    }

    for (int c = 0; c <= right; c++) {
        int sum = 0;
        for (int dr = -1; dr <= 1; dr++) {
            int nr = dr;
            if (nr < 0 || nr > bottom) {
                continue;
            }
            for (int dc = -1; dc <= 1; dc++) {
                int nc = c + dc;
                if (nc < 0 || nc > right) {
                    continue;
                }
                sum += matrix[nr * cols + nc];
            }
        }
        out[c] = sum;
    }

    for (int r = 1; r < bottom; r++) {
        {
            int c = 0;
            int sum = 0;
            for (int dr = -1; dr <= 1; dr++) {
                int nr = r + dr;
                if (nr < 0 || nr > bottom) {
                    continue;
                }
                for (int dc = -1; dc <= 1; dc++) {
                    int nc = c + dc;
                    if (nc < 0 || nc > right) {
                        continue;
                    }
                    sum += matrix[nr * cols + nc];
                }
            }
            out[r * cols] = sum;
        }

        const int32_t *row0 = (const int32_t *)(matrix + (r - 1) * cols);
        const int32_t *row1 = (const int32_t *)(matrix + r * cols);
        const int32_t *row2 = (const int32_t *)(matrix + (r + 1) * cols);
        int32_t *out_row = (int32_t *)(out + r * cols);

        int c = 1;
        int interior_end = right - 1;
        while (c <= interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));
            int chunk = (int)vl;

            vint32m1_t up = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t mid = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t down = __riscv_vle32_v_i32m1(row2 + c, vl);

            vint32m1_t up_l = __riscv_vslide1up_vx_i32m1(up, row0[c - 1], vl);
            vint32m1_t up_r = __riscv_vslide1down_vx_i32m1(up, row0[c + chunk], vl);
            vint32m1_t mid_l = __riscv_vslide1up_vx_i32m1(mid, row1[c - 1], vl);
            vint32m1_t mid_r = __riscv_vslide1down_vx_i32m1(mid, row1[c + chunk], vl);
            vint32m1_t down_l = __riscv_vslide1up_vx_i32m1(down, row2[c - 1], vl);
            vint32m1_t down_r = __riscv_vslide1down_vx_i32m1(down, row2[c + chunk], vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up, vl);
            sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, down_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, down, vl);
            sum = __riscv_vadd_vv_i32m1(sum, down_r, vl);

            __riscv_vse32_v_i32m1(out_row + c, sum, vl);
            c += chunk;
        }

        {
            int c_right = right;
            int sum = 0;
            for (int dr = -1; dr <= 1; dr++) {
                int nr = r + dr;
                if (nr < 0 || nr > bottom) {
                    continue;
                }
                for (int dc = -1; dc <= 1; dc++) {
                    int nc = c_right + dc;
                    if (nc < 0 || nc > right) {
                        continue;
                    }
                    sum += matrix[nr * cols + nc];
                }
            }
            out[r * cols + c_right] = sum;
        }
    }

    for (int c = 0; c <= right; c++) {
        int sum = 0;
        for (int dr = -1; dr <= 1; dr++) {
            int nr = bottom + dr;
            if (nr < 0 || nr > bottom) {
                continue;
            }
            for (int dc = -1; dc <= 1; dc++) {
                int nc = c + dc;
                if (nc < 0 || nc > right) {
                    continue;
                }
                sum += matrix[nr * cols + nc];
            }
        }
        out[bottom * cols + c] = sum;
    }

    return (bottom + 1) * (right + 1);
}
