/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1971
 * Dataset record id: teacher::codenet_4744197ddeee4be0_variant_a::grounded_direct_v1
 * sample_id: codenet_4744197ddeee4be0_variant_a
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
int flood_fill_weighted_sum(char *grid, int h, int w, int start_x, int start_y,
                            char target, char mark, const int *weights, int *stack)
{
    if (!grid || !weights || !stack || h <= 0 || w <= 0) return 0;
    if ((unsigned)start_x >= (unsigned)h || (unsigned)start_y >= (unsigned)w) return 0;

    int start = start_x * w + start_y;
    if (grid[start] != target) return 0;

    int dx[4] = {-1, 1, 0, 0};
    int dy[4] = {0, 0, -1, 1};
    int top = 0;
    int sum = 0;
    int total = h * w;

    stack[top++] = start;
    grid[start] = mark;

    while (top > 0) {
        int idx = stack[--top];
        sum += weights[idx];

        int x = idx / w;
        int y = idx - x * w;

        for (int k = 0; k < 4; ++k) {
            int nx = x + dx[k];
            int ny = y + dy[k];
            if ((unsigned)nx < (unsigned)h && (unsigned)ny < (unsigned)w) {
                int ni = nx * w + ny;
                if (grid[ni] == target) {
                    grid[ni] = mark;
                    if (top < total) {
                        stack[top++] = ni;
                    }
                }
            }
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int flood_fill_weighted_sum(char *grid, int h, int w, int start_x, int start_y, char target, char mark, const int *weights, int *stack)
{
    if (!grid || !weights || !stack || h <= 0 || w <= 0) return 0;
    if ((unsigned)start_x >= (unsigned)h || (unsigned)start_y >= (unsigned)w) return 0;

    int start = start_x * w + start_y;
    if (grid[start] != target) return 0;

    int dx[4] = {-1, 1, 0, 0};
    int dy[4] = {0, 0, -1, 1};
    int total = h * w;

    if (mark == target) {
        int top = 0;
        int sum = 0;
        stack[top++] = start;
        grid[start] = mark;

        while (top > 0) {
            int idx = stack[--top];
            sum += weights[idx];

            int x = idx / w;
            int y = idx - x * w;

            for (int k = 0; k < 4; ++k) {
                int nx = x + dx[k];
                int ny = y + dy[k];
                if ((unsigned)nx < (unsigned)h && (unsigned)ny < (unsigned)w) {
                    int ni = nx * w + ny;
                    if (grid[ni] == target) {
                        grid[ni] = mark;
                        if (top < total) {
                            stack[top++] = ni;
                        }
                    }
                }
            }
        }
        return sum;
    }

    int top = 0;
    int visited = 0;

    stack[top++] = start;
    grid[start] = mark;

    while (top > 0) {
        int idx = stack[--top];
        stack[total - 1 - visited] = idx;
        ++visited;

        int x = idx / w;
        int y = idx - x * w;

        for (int k = 0; k < 4; ++k) {
            int nx = x + dx[k];
            int ny = y + dy[k];
            if ((unsigned)nx < (unsigned)h && (unsigned)ny < (unsigned)w) {
                int ni = nx * w + ny;
                if (grid[ni] == target) {
                    grid[ni] = mark;
                    if (top < total - visited) {
                        stack[top++] = ni;
                    }
                }
            }
        }
    }

    for (int i = 0; i < visited; ++i) {
        stack[i] = weights[stack[total - 1 - i]];
    }

    size_t n = (size_t)visited;
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    size_t i = 0;
    size_t vec_n = (vl != 0) ? (n / vl) * vl : 0;
    for (; i < vec_n; i += vl) {
        vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(stack + i), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vw, vl);
    }

    int32_t tail = 0;
    for (; i < n; ++i) {
        tail += (int32_t)stack[i];
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t total_sum = 0;
    __riscv_vse32_v_i32m1(&total_sum, vsum, 1);
    return (int)(total_sum + tail);
}
