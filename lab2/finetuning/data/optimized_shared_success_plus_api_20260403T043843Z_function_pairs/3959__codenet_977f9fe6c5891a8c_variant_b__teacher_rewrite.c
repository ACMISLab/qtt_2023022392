/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3959
 * Dataset record id: teacher::codenet_977f9fe6c5891a8c_variant_b::grounded_direct_v1
 * sample_id: codenet_977f9fe6c5891a8c_variant_b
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
int select_dense_blocks(const int *matrix, int rows, int cols, int radius, int min_sum,
                        unsigned char *active, int *selected_idx, int max_selected) {
    if (!matrix || !active || !selected_idx || rows <= 0 || cols <= 0 || radius < 0 || max_selected < 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        active[i] = 1;
    }

    if (rows <= 2 * radius || cols <= 2 * radius) {
        for (int i = 0; i < total; ++i) {
            active[i] = 0;
        }
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r < radius || r >= rows - radius || c < radius || c >= cols - radius) {
                active[r * cols + c] = 0;
            }
        }
    }

    int picked = 0;
    for (int r = radius; r < rows - radius; ++r) {
        for (int c = radius; c < cols - radius; ++c) {
            int center = r * cols + c;
            if (!active[center]) {
                continue;
            }

            int local_sum = 0;
            for (int rr = r - radius; rr <= r + radius; ++rr) {
                int base = rr * cols;
                for (int cc = c - radius; cc <= c + radius; ++cc) {
                    local_sum += matrix[base + cc];
                }
            }

            if (local_sum >= min_sum) {
                if (picked < max_selected) {
                    selected_idx[picked] = center;
                }
                ++picked;

                for (int rr = r - radius; rr <= r + radius; ++rr) {
                    int base = rr * cols;
                    for (int cc = c - radius; cc <= c + radius; ++cc) {
                        active[base + cc] = 0;
                    }
                }
            } else {
                active[center] = 0;
            }
        }
    }

    return picked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_dense_blocks(const int *matrix, int rows, int cols, int radius, int min_sum, unsigned char *active, int *selected_idx, int max_selected)
{
    if (!matrix || !active || !selected_idx || rows <= 0 || cols <= 0 || radius < 0 || max_selected < 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(active + i, ones, vl);
        i += (int)vl;
    }

    if (rows <= 2 * radius || cols <= 2 * radius) {
        i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
            vuint8m1_t zeros = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(active + i, zeros, vl);
            i += (int)vl;
        }
        return 0;
    }

    if (radius > 0) {
        for (int r = 0; r < radius; ++r) {
            unsigned char *row = active + (ptrdiff_t)r * cols;
            int rem = cols;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                vuint8m1_t zeros = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vse8_v_u8m1(row, zeros, vl);
                row += vl;
                rem -= (int)vl;
            }
        }

        for (int r = rows - radius; r < rows; ++r) {
            unsigned char *row = active + (ptrdiff_t)r * cols;
            int rem = cols;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                vuint8m1_t zeros = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vse8_v_u8m1(row, zeros, vl);
                row += vl;
                rem -= (int)vl;
            }
        }

        for (int r = radius; r < rows - radius; ++r) {
            unsigned char *row = active + (ptrdiff_t)r * cols;

            int rem = radius;
            unsigned char *left = row;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                vuint8m1_t zeros = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vse8_v_u8m1(left, zeros, vl);
                left += vl;
                rem -= (int)vl;
            }

            rem = radius;
            unsigned char *right = row + (cols - radius);
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                vuint8m1_t zeros = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vse8_v_u8m1(right, zeros, vl);
                right += vl;
                rem -= (int)vl;
            }
        }
    }

    int picked = 0;
    int win = radius * 2 + 1;
    size_t vl_win = __riscv_vsetvl_e32m1((size_t)win);

    for (int r = radius; r < rows - radius; ++r) {
        for (int c = radius; c < cols - radius; ++c) {
            int center = r * cols + c;
            if (!active[center]) {
                continue;
            }

            __riscv_vsetvl_e32m1((size_t)win);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_win);

            for (int rr = r - radius; rr <= r + radius; ++rr) {
                const int *p = matrix + (ptrdiff_t)rr * cols + (c - radius);
                int rem = win;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    p += vl;
                    rem -= (int)vl;
                }
            }

            __riscv_vsetvl_e32m1((size_t)win);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vl_win), vl_win);
            int local_sum = __riscv_vmv_x_s_i32m1_i32(red);

            if (local_sum >= min_sum) {
                if (picked < max_selected) {
                    selected_idx[picked] = center;
                }
                ++picked;

                for (int rr = r - radius; rr <= r + radius; ++rr) {
                    unsigned char *ap = active + (ptrdiff_t)rr * cols + (c - radius);
                    int rem = win;
                    while (rem > 0) {
                        size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                        vuint8m1_t zeros = __riscv_vmv_v_x_u8m1(0, vl);
                        __riscv_vse8_v_u8m1(ap, zeros, vl);
                        ap += vl;
                        rem -= (int)vl;
                    }
                }
            } else {
                active[center] = 0;
            }
        }
    }

    return picked;
}
