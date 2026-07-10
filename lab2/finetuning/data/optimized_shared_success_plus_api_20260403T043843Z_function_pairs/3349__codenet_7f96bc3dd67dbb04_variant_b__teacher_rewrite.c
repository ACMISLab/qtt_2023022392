/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3349
 * Dataset record id: teacher::codenet_7f96bc3dd67dbb04_variant_b::grounded_direct_v1
 * sample_id: codenet_7f96bc3dd67dbb04_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
void build_prime_neighborhood_map(int maximum, int cols, int *table, int *matrix)
{
    if (maximum <= 0 || cols <= 0 || table == 0 || matrix == 0) {
        return;
    }

    int rows = (maximum + cols - 1) / cols;

    for (int i = 0; i < maximum; ++i) {
        table[i] = (i >= 2) ? 1 : 0;
    }

    for (int i = 2; i <= maximum / i; ++i) {
        if (table[i]) {
            for (int j = i * i; j < maximum; j += i) {
                table[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int sum = 0;

            if (idx < maximum) {
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int nidx = row_base + nc;
                        if (nidx < maximum) {
                            sum += table[nidx];
                        }
                    }
                }
            }

            matrix[idx] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighborhood_map(int maximum, int cols, int *table, int *matrix)
{
    if (maximum <= 0 || cols <= 0 || table == 0 || matrix == 0) {
        return;
    }

    int rows = (maximum + cols - 1) / cols;

    table[0] = 0;
    if (maximum > 1) {
        table[1] = 0;
    }
    for (int i = 2; i < maximum; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(maximum - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(table + i, ones, vl);
        i += (int)vl;
    }

    for (int i = 2; i <= maximum / i; ++i) {
        if (table[i]) {
            for (int j = i * i; j < maximum; j += i) {
                table[j] = 0;
            }
        }
    }

    int full_rows = maximum / cols;
    int has_interior = (cols >= 3 && full_rows >= 3);

    if (has_interior) {
        for (int r = 1; r <= full_rows - 2; ++r) {
            int count = cols - 2;
            int off = 0;
            int up = (r - 1) * cols;
            int mid = r * cols;
            int dn = (r + 1) * cols;

            while (off < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - off));
                int c0 = 1 + off;

                vint32m1_t s0 = __riscv_vle32_v_i32m1(table + up + c0 - 1, vl);
                vint32m1_t s1 = __riscv_vle32_v_i32m1(table + up + c0, vl);
                vint32m1_t s2 = __riscv_vle32_v_i32m1(table + up + c0 + 1, vl);
                vint32m1_t s3 = __riscv_vle32_v_i32m1(table + mid + c0 - 1, vl);
                vint32m1_t s4 = __riscv_vle32_v_i32m1(table + mid + c0, vl);
                vint32m1_t s5 = __riscv_vle32_v_i32m1(table + mid + c0 + 1, vl);
                vint32m1_t s6 = __riscv_vle32_v_i32m1(table + dn + c0 - 1, vl);
                vint32m1_t s7 = __riscv_vle32_v_i32m1(table + dn + c0, vl);
                vint32m1_t s8 = __riscv_vle32_v_i32m1(table + dn + c0 + 1, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s3, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s4, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s5, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s6, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s7, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s8, vl);

                __riscv_vse32_v_i32m1(matrix + mid + c0, sum, vl);
                off += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            if (has_interior && r >= 1 && r <= full_rows - 2 && c >= 1 && c <= cols - 2) {
                continue;
            }

            int idx = row_base + c;
            int sum = 0;

            if (idx < maximum) {
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int nidx = row_base + nc;
                        if (nidx < maximum) {
                            sum += table[nidx];
                        }
                    }
                }
            }

            matrix[idx] = sum;
        }
    }
}
