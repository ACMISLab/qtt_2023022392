/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4508
 * Dataset record id: teacher::codenet_ae299346c65f7a34_variant_b::grounded_direct_v1
 * sample_id: codenet_ae299346c65f7a34_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int parse_and_stencil_blocked(const char *buf, int len, int rows, int cols, int grid[rows][cols], int neigh[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    int r = 0;
    int c = 0;
    int filled = 0;

    while (filled < total) {
        int neg = 0;
        int x = 0;
        int has_digit = 0;

        while (i < len && (buf[i] < '0' || buf[i] > '9')) {
            neg |= (buf[i] == '-');
            i++;
        }

        while (i < len && buf[i] >= '0' && buf[i] <= '9') {
            x = (x << 3) + (x << 1) + (buf[i] ^ 48);
            i++;
            has_digit = 1;
        }

        if (!has_digit) {
            break;
        }

        grid[r][c] = neg ? -x : x;
        c++;
        if (c == cols) {
            c = 0;
            r++;
        }
        filled++;
    }

    while (filled < total) {
        grid[r][c] = 0;
        c++;
        if (c == cols) {
            c = 0;
            r++;
        }
        filled++;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            int rr = br;
            while (rr < r_end) {
                int cc = bc;
                while (cc < c_end) {
                    int sum = grid[rr][cc];
                    if (rr > 0) sum += grid[rr - 1][cc];
                    if (rr + 1 < rows) sum += grid[rr + 1][cc];
                    if (cc > 0) sum += grid[rr][cc - 1];
                    if (cc + 1 < cols) sum += grid[rr][cc + 1];
                    neigh[rr][cc] = sum;
                    cc++;
                }
                rr++;
            }

            bc += 4;
        }

        br += 4;
    }

    return filled;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_and_stencil_blocked(const char *buf, int len, int rows, int cols, int grid[rows][cols], int neigh[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    int r = 0;
    int c = 0;
    int filled = 0;

    while (filled < total) {
        int neg = 0;
        int x = 0;
        int has_digit = 0;

        while (i < len && (buf[i] < '0' || buf[i] > '9')) {
            neg |= (buf[i] == '-');
            i++;
        }

        while (i < len && buf[i] >= '0' && buf[i] <= '9') {
            x = (x << 3) + (x << 1) + (buf[i] ^ 48);
            i++;
            has_digit = 1;
        }

        if (!has_digit) {
            break;
        }

        grid[r][c] = neg ? -x : x;
        c++;
        if (c == cols) {
            c = 0;
            r++;
        }
        filled++;
    }

    {
        int remaining = total - filled;
        if (remaining > 0) {
            int32_t *p = (int32_t *)&grid[r][c];
            size_t idx = 0;
            while (idx < (size_t)remaining) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining - idx);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(p + idx, vz, vl);
                idx += vl;
            }
            filled = total;
        }
    }

    if (rows == 1 || cols == 1) {
        int rr = 0;
        while (rr < rows) {
            int cc = 0;
            while (cc < cols) {
                int sum = grid[rr][cc];
                if (rr > 0) sum += grid[rr - 1][cc];
                if (rr + 1 < rows) sum += grid[rr + 1][cc];
                if (cc > 0) sum += grid[rr][cc - 1];
                if (cc + 1 < cols) sum += grid[rr][cc + 1];
                neigh[rr][cc] = sum;
                cc++;
            }
            rr++;
        }
        return filled;
    }

    {
        neigh[0][0] = grid[0][0] + grid[1][0] + grid[0][1];
        int lastc = cols - 1;
        neigh[0][lastc] = grid[0][lastc] + grid[1][lastc] + grid[0][lastc - 1];

        if (cols > 2) {
            int cc = 1;
            int end = cols - 1;
            while (cc < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - cc));
                vint32m1_t v_center = __riscv_vle32_v_i32m1(&grid[0][cc], vl);
                vint32m1_t v_down = __riscv_vle32_v_i32m1(&grid[1][cc], vl);
                vint32m1_t v_left = __riscv_vle32_v_i32m1(&grid[0][cc - 1], vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1(&grid[0][cc + 1], vl);

                vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_down, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                __riscv_vse32_v_i32m1(&neigh[0][cc], v_sum, vl);
                cc += (int)vl;
            }
        }
    }

    {
        int last = rows - 1;
        neigh[last][0] = grid[last][0] + grid[last - 1][0] + grid[last][1];
        int lastc = cols - 1;
        neigh[last][lastc] = grid[last][lastc] + grid[last - 1][lastc] + grid[last][lastc - 1];

        if (cols > 2) {
            int cc = 1;
            int end = cols - 1;
            while (cc < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - cc));
                vint32m1_t v_center = __riscv_vle32_v_i32m1(&grid[last][cc], vl);
                vint32m1_t v_up = __riscv_vle32_v_i32m1(&grid[last - 1][cc], vl);
                vint32m1_t v_left = __riscv_vle32_v_i32m1(&grid[last][cc - 1], vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1(&grid[last][cc + 1], vl);

                vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                __riscv_vse32_v_i32m1(&neigh[last][cc], v_sum, vl);
                cc += (int)vl;
            }
        }
    }

    int rr = 1;
    while (rr + 1 < rows) {
        neigh[rr][0] = grid[rr][0] + grid[rr - 1][0] + grid[rr + 1][0] + grid[rr][1];
        neigh[rr][cols - 1] = grid[rr][cols - 1] + grid[rr - 1][cols - 1] + grid[rr + 1][cols - 1] + grid[rr][cols - 2];

        int cc = 1;
        int end = cols - 1;
        while (cc < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - cc));
            vint32m1_t v_center = __riscv_vle32_v_i32m1(&grid[rr][cc], vl);
            vint32m1_t v_up = __riscv_vle32_v_i32m1(&grid[rr - 1][cc], vl);
            vint32m1_t v_down = __riscv_vle32_v_i32m1(&grid[rr + 1][cc], vl);
            vint32m1_t v_left = __riscv_vle32_v_i32m1(&grid[rr][cc - 1], vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1(&grid[rr][cc + 1], vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

            __riscv_vse32_v_i32m1(&neigh[rr][cc], v_sum, vl);
            cc += (int)vl;
        }

        rr++;
    }

    return filled;
}
