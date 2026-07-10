/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1734
 * Dataset record id: teacher::codenet_3e3c6f834e5156e7_variant_b::grounded_direct_v1
 * sample_id: codenet_3e3c6f834e5156e7_variant_b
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
int scatter_keys_to_expanded_matrix(const int *keys, int length, int old_capacity, int rows, int cols, int *grid, int *neighbor_count)
{
    if (!keys || !grid || !neighbor_count || length < 0 || old_capacity <= 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int new_capacity = old_capacity << 1;
    int cells = rows * cols;
    if (new_capacity <= 0 || cells < new_capacity) {
        return -2;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            grid[base + c] = -1;
            neighbor_count[base + c] = 0;
        }
    }

    for (int i = 0; i < length; ++i) {
        unsigned int h = ((unsigned int)keys[i] * 2654435761u) ^ (unsigned int)(i * 2246822519u);
        int idx = (int)(h % (unsigned int)new_capacity);
        int probes = 0;

        while (probes < new_capacity) {
            int row = idx / cols;
            int col = idx - row * cols;
            int pos = row * cols + col;

            if (grid[pos] == -1) {
                grid[pos] = keys[i];
                break;
            }

            idx++;
            if (idx == new_capacity) {
                idx = 0;
            }
            probes++;
        }

        if (probes == new_capacity) {
            return -3;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center = r * cols + c;
            if (center >= new_capacity || grid[center] == -1) {
                continue;
            }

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

                    int npos = nr * cols + nc;
                    if (npos < new_capacity && grid[npos] != -1) {
                        sum++;
                    }
                }
            }
            neighbor_count[center] = sum;
        }
    }

    return new_capacity;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scatter_keys_to_expanded_matrix(const int *keys, int length, int old_capacity, int rows, int cols, int *grid, int *neighbor_count)
{
    if (!keys || !grid || !neighbor_count || length < 0 || old_capacity <= 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int new_capacity = old_capacity << 1;
    int cells = rows * cols;
    if (new_capacity <= 0 || cells < new_capacity) {
        return -2;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(grid + base + c), vneg1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(neighbor_count + base + c), vzero, vl);
            c += (int)vl;
        }
    }

    for (int i = 0; i < length; ++i) {
        unsigned int h = ((unsigned int)keys[i] * 2654435761u) ^ (unsigned int)(i * 2246822519u);
        int idx = (int)(h % (unsigned int)new_capacity);
        int probes = 0;

        while (probes < new_capacity) {
            if (grid[idx] == -1) {
                grid[idx] = keys[i];
                break;
            }

            idx++;
            if (idx == new_capacity) {
                idx = 0;
            }
            probes++;
        }

        if (probes == new_capacity) {
            return -3;
        }
    }

    int last_row = (new_capacity - 1) / cols;
    for (int r = 0; r <= last_row; ++r) {
        int base_mid = r * cols;
        int base_up = (r > 0) ? (base_mid - cols) : 0;
        int base_dn = ((r + 1) < rows) ? (base_mid + cols) : 0;

        int prev_up = 0;
        int prev_mid = 0;
        int prev_dn = 0;

        int c = 0;
        while (c < cols) {
            int center = base_mid + c;
            if (center >= new_capacity) {
                break;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            if (center + (int)vl > new_capacity) {
                vl = __riscv_vsetvl_e32m1((size_t)(new_capacity - center));
            }

            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t v_grid_mid = __riscv_vle32_v_i32m1((const int32_t *)(grid + base_mid + c), vl);
            vbool32_t m_mid = __riscv_vmsne_vx_i32m1_b32(v_grid_mid, -1, vl);
            vint32m1_t v_occ_mid = __riscv_vadd_vx_i32m1_m(m_mid, v_zero, 1, vl);

            vint32m1_t v_occ_up;
            if (r > 0) {
                vint32m1_t v_grid_up = __riscv_vle32_v_i32m1((const int32_t *)(grid + base_up + c), vl);
                vbool32_t m_up = __riscv_vmsne_vx_i32m1_b32(v_grid_up, -1, vl);
                v_occ_up = __riscv_vadd_vx_i32m1_m(m_up, v_zero, 1, vl);
            } else {
                v_occ_up = v_zero;
            }

            vint32m1_t v_occ_dn;
            if ((r + 1) < rows) {
                vint32m1_t v_grid_dn = __riscv_vle32_v_i32m1((const int32_t *)(grid + base_dn + c), vl);
                vbool32_t m_dn = __riscv_vmsne_vx_i32m1_b32(v_grid_dn, -1, vl);
                v_occ_dn = __riscv_vadd_vx_i32m1_m(m_dn, v_zero, 1, vl);
            } else {
                v_occ_dn = v_zero;
            }

            int next_up = 0;
            int next_mid = 0;
            int next_dn = 0;
            int next_col = c + (int)vl;
            if (next_col < cols) {
                if (r > 0) {
                    next_up = (grid[base_up + next_col] != -1);
                }
                next_mid = (grid[base_mid + next_col] != -1);
                if ((r + 1) < rows) {
                    next_dn = (grid[base_dn + next_col] != -1);
                }
            }

            vint32m1_t v_l_up = __riscv_vslide1up_vx_i32m1(v_occ_up, prev_up, vl);
            vint32m1_t v_r_up = __riscv_vslide1down_vx_i32m1(v_occ_up, next_up, vl);
            vint32m1_t v_h_up = __riscv_vadd_vv_i32m1(v_l_up, v_occ_up, vl);
            v_h_up = __riscv_vadd_vv_i32m1(v_h_up, v_r_up, vl);

            vint32m1_t v_l_mid = __riscv_vslide1up_vx_i32m1(v_occ_mid, prev_mid, vl);
            vint32m1_t v_r_mid = __riscv_vslide1down_vx_i32m1(v_occ_mid, next_mid, vl);
            vint32m1_t v_h_mid = __riscv_vadd_vv_i32m1(v_l_mid, v_occ_mid, vl);
            v_h_mid = __riscv_vadd_vv_i32m1(v_h_mid, v_r_mid, vl);

            vint32m1_t v_l_dn = __riscv_vslide1up_vx_i32m1(v_occ_dn, prev_dn, vl);
            vint32m1_t v_r_dn = __riscv_vslide1down_vx_i32m1(v_occ_dn, next_dn, vl);
            vint32m1_t v_h_dn = __riscv_vadd_vv_i32m1(v_l_dn, v_occ_dn, vl);
            v_h_dn = __riscv_vadd_vv_i32m1(v_h_dn, v_r_dn, vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_h_up, v_h_mid, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_h_dn, vl);

            __riscv_vse32_v_i32m1_m(m_mid, (int32_t *)(neighbor_count + base_mid + c), v_sum, vl);

            int last_col = c + (int)vl - 1;
            if (r > 0) {
                prev_up = (grid[base_up + last_col] != -1);
            }
            prev_mid = (grid[base_mid + last_col] != -1);
            if ((r + 1) < rows) {
                prev_dn = (grid[base_dn + last_col] != -1);
            }

            c += (int)vl;
        }
    }

    return new_capacity;
}
