/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6125
 * Dataset record id: teacher::codenet_7659880cf11da071_variant_b::whitelist_strict_v1
 * sample_id: codenet_7659880cf11da071_variant_b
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
int flood_region_neighbor_accumulate(const char *mask,
                                     const int *field,
                                     int h,
                                     int w,
                                     int start_y,
                                     int start_x,
                                     char target,
                                     unsigned char *visited,
                                     int *stack_y,
                                     int *stack_x,
                                     int stack_cap,
                                     int *region_size,
                                     long long *neighbor_sum) {
    int dir_y[4] = {-1, 1, 0, 0};
    int dir_x[4] = {0, 0, -1, 1};
    int top = 0;
    int area = 0;
    long long acc = 0;

    if (!mask || !field || !visited || !stack_y || !stack_x || h <= 0 || w <= 0 || stack_cap <= 0) {
        return -1;
    }
    if (region_size) {
        *region_size = 0;
    }
    if (neighbor_sum) {
        *neighbor_sum = 0;
    }
    if (start_y < 0 || start_y >= h || start_x < 0 || start_x >= w) {
        return 0;
    }

    {
        int start_idx = start_y * w + start_x;
        if (mask[start_idx] != target || visited[start_idx]) {
            return 0;
        }
        visited[start_idx] = 1;
    }

    stack_y[top] = start_y;
    stack_x[top] = start_x;
    top++;

    while (top > 0) {
        int y, x, k, dy, dx;
        top--;
        y = stack_y[top];
        x = stack_x[top];
        area++;

        for (dy = -1; dy <= 1; dy++) {
            int ny = y + dy;
            if (ny < 0 || ny >= h) {
                continue;
            }
            for (dx = -1; dx <= 1; dx++) {
                int nx = x + dx;
                if (nx < 0 || nx >= w) {
                    continue;
                }
                acc += (long long)field[ny * w + nx];
            }
        }

        for (k = 0; k < 4; k++) {
            int ny = y + dir_y[k];
            int nx = x + dir_x[k];
            if (ny >= 0 && ny < h && nx >= 0 && nx < w) {
                int nidx = ny * w + nx;
                if (!visited[nidx] && mask[nidx] == target) {
                    if (top >= stack_cap) {
                        if (region_size) {
                            *region_size = area;
                        }
                        if (neighbor_sum) {
                            *neighbor_sum = acc;
                        }
                        return -2;
                    }
                    visited[nidx] = 1;
                    stack_y[top] = ny;
                    stack_x[top] = nx;
                    top++;
                }
            }
        }
    }

    if (region_size) {
        *region_size = area;
    }
    if (neighbor_sum) {
        *neighbor_sum = acc;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int flood_region_neighbor_accumulate(const char *mask, const int *field, int h, int w, int start_y, int start_x, char target, unsigned char *visited, int *stack_y, int *stack_x, int stack_cap, int *region_size, long long *neighbor_sum)
{
    const int dir_y[4] = {-1, 1, 0, 0};
    const int dir_x[4] = {0, 0, -1, 1};
    int top = 0;
    int area = 0;
    int overflow = 0;
    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)3);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);

    if (!mask || !field || !visited || !stack_y || !stack_x || h <= 0 || w <= 0 || stack_cap <= 0) {
        return -1;
    }
    if (region_size) {
        *region_size = 0;
    }
    if (neighbor_sum) {
        *neighbor_sum = 0;
    }
    if (start_y < 0 || start_y >= h || start_x < 0 || start_x >= w) {
        return 0;
    }

    {
        int start_idx = start_y * w + start_x;
        if (mask[start_idx] != target || visited[start_idx]) {
            return 0;
        }
        visited[start_idx] = 1;
    }

    stack_y[top] = start_y;
    stack_x[top] = start_x;
    top++;

    while (top > 0) {
        int y, x, k, dy, dx;
        top--;
        y = stack_y[top];
        x = stack_x[top];
        area++;

        for (dy = -1; dy <= 1; dy++) {
            int ny = y + dy;
            if (ny < 0 || ny >= h) {
                continue;
            }
            {
                int x0 = x - 1;
                int x1 = x + 1;
                if (x0 < 0) {
                    x0 = 0;
                }
                if (x1 >= w) {
                    x1 = w - 1;
                }

                const int *row_ptr = field + ny * w + x0;
                int remaining = x1 - x0 + 1;

                dx = 0;
                while (dx < remaining) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - dx));
                    vint32m1_t vrow32 = __riscv_vle32_v_i32m1(row_ptr + dx, vl);
                    vint64m2_t vrow64 = __riscv_vsext_vf2_i64m2(vrow32, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vrow64, vl);
                    dx += (int)vl;
                }
            }
        }

        for (k = 0; k < 4; k++) {
            int ny = y + dir_y[k];
            int nx = x + dir_x[k];
            if (ny >= 0 && ny < h && nx >= 0 && nx < w) {
                int nidx = ny * w + nx;
                if (!visited[nidx] && mask[nidx] == target) {
                    if (top >= stack_cap) {
                        overflow = 1;
                        break;
                    }
                    visited[nidx] = 1;
                    stack_y[top] = ny;
                    stack_x[top] = nx;
                    top++;
                }
            }
        }
        if (overflow) {
            break;
        }
    }

    long long acc;
    {
        int64_t red_out[1];
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, (size_t)1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl_acc);
        __riscv_vse64_v_i64m1(red_out, vsum, (size_t)1);
        acc = (long long)red_out[0];
    }

    if (region_size) {
        *region_size = area;
    }
    if (neighbor_sum) {
        *neighbor_sum = acc;
    }
    if (overflow) {
        return -2;
    }
    return 1;
}
