/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0593
 * Dataset record id: teacher::codenet_23a224a0d9729fe6_variant_b::minimal_main_loop_v1
 * sample_id: codenet_23a224a0d9729fe6_variant_b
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
void blocked_prime_neighborhood_sum(const int *grid, int rows, int cols, int max_value, unsigned char *prime_table, int *out) {
    if (!grid || !prime_table || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int v = 0; v <= max_value; ++v) {
        prime_table[v] = 1;
    }
    prime_table[0] = 0;
    if (max_value >= 1) {
        prime_table[1] = 0;
    }

    for (int i = 2; i * i <= max_value; ++i) {
        if (prime_table[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                prime_table[j] = 0;
            }
        }
    }

    const int tile = 4;
    for (int rb = 0; rb < rows; rb += tile) {
        int r_end = rb + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += tile) {
            int c_end = cb + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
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

                            int value = grid[nr * cols + nc];
                            if (value >= 0 && value <= max_value && prime_table[value]) {
                                sum += value;
                            }
                        }
                    }

                    out[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_prime_neighborhood_sum(const int *grid, int rows, int cols, int max_value, unsigned char *prime_table, int *out)
{
    if (!grid || !prime_table || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    unsigned char *pt = prime_table;
    int pt_len = max_value + 1;
    for (int v = 0; v < pt_len; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(pt_len - v));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((unsigned char)1, vl);
        __riscv_vse8_v_u8m1(pt + v, vone, vl);
        v += (int)vl;
    }
    pt[0] = 0;
    if (max_value >= 1) {
        pt[1] = 0;
    }

    for (int i = 2; (long long)i * (long long)i <= (long long)max_value; ++i) {
        if (pt[i]) {
            int j0 = i * i;
            int count = (max_value - j0) / i + 1;
            int off = 0;
            ptrdiff_t byte_stride = (ptrdiff_t)i;
            while (off < count) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(count - off));
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((unsigned char)0, vl);
                __riscv_vsse8_v_u8m1(pt + j0 + off * i, byte_stride, vzero, vl);
                off += (int)vl;
            }
        }
    }

    const int tile = 4;
    for (int rb = 0; rb < rows; rb += tile) {
        int r_end = rb + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += tile) {
            int c_end = cb + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if ((unsigned)nr >= (unsigned)rows) {
                            continue;
                        }

                        int base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if ((unsigned)nc >= (unsigned)cols) {
                                continue;
                            }

                            int value = grid[base + nc];
                            unsigned int u = (unsigned int)value;
                            if (u <= (unsigned int)max_value && pt[u]) {
                                sum += value;
                            }
                        }
                    }

                    out[r * cols + c] = sum;
                }
            }
        }
    }
}
