/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2637
 * Dataset record id: teacher::codenet_6041137ee7991129_variant_b::grounded_direct_v1
 * sample_id: codenet_6041137ee7991129_variant_b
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
void prime_neighborhood_sum(const int *matrix, int *out, int rows, int cols)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int v = matrix[nr * cols + nc];
                    if (v < 2) {
                        continue;
                    }

                    int is_composite = 0;
                    for (int d = 2; d * d <= v; ++d) {
                        if (v % d == 0) {
                            is_composite = 1;
                            break;
                        }
                    }

                    if (!is_composite) {
                        sum += v;
                    }
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_sum(const int *matrix, int *out, int rows, int cols)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int prime_map[rows * cols];
    for (int i = 0; i < rows * cols; ++i) {
        int v = matrix[i];
        if (v < 2) {
            prime_map[i] = 0;
            continue;
        }

        int is_composite = 0;
        for (int d = 2; d <= v / d; ++d) {
            if (v % d == 0) {
                is_composite = 1;
                break;
            }
        }
        prime_map[i] = is_composite ? 0 : v;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (int edge_idx = 0; edge_idx < (cols == 1 ? 1 : 2); ++edge_idx) {
            int c = (edge_idx == 0) ? 0 : (cols - 1);
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += prime_map[nr * cols + nc];
                }
            }
            out[row_base + c] = sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                const int32_t *row_ptr = (const int32_t *)(prime_map + nr * cols);
                const int32_t *center = row_ptr + c;
                vint32m1_t vmid = __riscv_vle32_v_i32m1(center, vl);
                int32_t left_fill = (int32_t)row_ptr[c - 1];
                int32_t right_fill = (int32_t)row_ptr[c + (int)vl];
                vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vmid, left_fill, vl);
                vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vmid, right_fill, vl);

                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vmid, vleft, vl);
                vtmp = __riscv_vadd_vv_i32m1(vtmp, vright, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + row_base + c), vsum, vl);
            c += (int)vl;
        }
    }
}
