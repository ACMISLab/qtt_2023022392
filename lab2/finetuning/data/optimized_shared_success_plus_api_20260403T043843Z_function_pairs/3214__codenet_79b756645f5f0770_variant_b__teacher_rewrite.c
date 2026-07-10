/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3214
 * Dataset record id: teacher::codenet_79b756645f5f0770_variant_b::grounded_direct_v1
 * sample_id: codenet_79b756645f5f0770_variant_b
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
int are_open_rooms_fully_reachable(const int *rooms, int rows, int cols, int start_row, int start_col) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int open_count = 0;
    int visited[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            visited[r][c] = 0;
            if (rooms[r * cols + c] != 0) {
                open_count++;
            }
        }
    }

    if (open_count == 0) {
        return 1;
    }

    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (rooms[start_row * cols + start_col] == 0) {
        return 0;
    }

    visited[start_row][start_col] = 1;

    int changed = 1;
    while (changed) {
        changed = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (visited[r][c] || rooms[r * cols + c] == 0) {
                    continue;
                }

                int neighbor_sum = 0;
                if (r > 0) {
                    neighbor_sum += visited[r - 1][c];
                }
                if (r + 1 < rows) {
                    neighbor_sum += visited[r + 1][c];
                }
                if (c > 0) {
                    neighbor_sum += visited[r][c - 1];
                }
                if (c + 1 < cols) {
                    neighbor_sum += visited[r][c + 1];
                }

                if (neighbor_sum > 0) {
                    visited[r][c] = 1;
                    changed = 1;
                }
            }
        }
    }

    int visited_open = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (visited[r][c] && rooms[r * cols + c] != 0) {
                visited_open++;
            }
        }
    }

    return visited_open == open_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int are_open_rooms_fully_reachable(const int *rooms, int rows, int cols, int start_row, int start_col)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int open_count = 0;
    int visited[rows][cols];

    int *visited_flat = &visited[0][0];

    for (int r = 0; r < rows; ++r) {
        const int *room_row = rooms + r * cols;
        int *vis_row = visited_flat + r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_rooms = __riscv_vle32_v_i32m1((const int32_t *)(room_row + c), vl);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(vis_row + c), v_zero, vl);
            vbool32_t m_open = __riscv_vmsne_vx_i32m1_b32(v_rooms, 0, vl);
            open_count += (int)__riscv_vcpop_m_b32(m_open, vl);
            c += (int)vl;
        }
    }

    if (open_count == 0) {
        return 1;
    }

    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (rooms[start_row * cols + start_col] == 0) {
        return 0;
    }

    visited[start_row][start_col] = 1;

    int changed = 1;
    while (changed) {
        changed = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (visited[r][c] || rooms[r * cols + c] == 0) {
                    continue;
                }

                int neighbor_sum = 0;
                if (r > 0) {
                    neighbor_sum += visited[r - 1][c];
                }
                if (r + 1 < rows) {
                    neighbor_sum += visited[r + 1][c];
                }
                if (c > 0) {
                    neighbor_sum += visited[r][c - 1];
                }
                if (c + 1 < cols) {
                    neighbor_sum += visited[r][c + 1];
                }

                if (neighbor_sum > 0) {
                    visited[r][c] = 1;
                    changed = 1;
                }
            }
        }
    }

    int visited_open = 0;
    for (int r = 0; r < rows; ++r) {
        const int *room_row = rooms + r * cols;
        int *vis_row = visited_flat + r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_rooms = __riscv_vle32_v_i32m1((const int32_t *)(room_row + c), vl);
            vint32m1_t v_vis = __riscv_vle32_v_i32m1((const int32_t *)(vis_row + c), vl);
            vbool32_t m_open = __riscv_vmsne_vx_i32m1_b32(v_rooms, 0, vl);
            vbool32_t m_vis = __riscv_vmsne_vx_i32m1_b32(v_vis, 0, vl);
            vbool32_t m_both = __riscv_vmand_mm_b32(m_open, m_vis, vl);
            visited_open += (int)__riscv_vcpop_m_b32(m_both, vl);
            c += (int)vl;
        }
    }

    return visited_open == open_count;
}
