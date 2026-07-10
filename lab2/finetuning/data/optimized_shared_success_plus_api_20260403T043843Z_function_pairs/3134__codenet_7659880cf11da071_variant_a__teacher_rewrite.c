/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3134
 * Dataset record id: teacher::codenet_7659880cf11da071_variant_a::grounded_direct_v1
 * sample_id: codenet_7659880cf11da071_variant_a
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
int accumulate_region_stride_score(const char *grid, int h, int w, char sym,
                                  unsigned char *visited, int *stack, int stack_capacity) {
    if (!grid || !visited || !stack || h <= 0 || w <= 0) {
        return 0;
    }

    int cells = h * w;
    if (stack_capacity < cells) {
        return -1;
    }

    for (int i = 0; i < cells; ++i) {
        visited[i] = 0;
    }

    const int dy[4] = {-1, 1, 0, 0};
    const int dx[4] = {0, 0, -1, 1};
    int total_score = 0;

    for (int seed = 0; seed < cells; ++seed) {
        if (visited[seed] || grid[seed] != sym) {
            continue;
        }

        int top = 0;
        int area = 0;
        int boundary = 0;
        stack[top++] = seed;
        visited[seed] = 1;

        while (top > 0) {
            int idx = stack[--top];
            int y = idx / w;
            int x = idx - y * w;
            area++;

            for (int k = 0; k < 4; ++k) {
                int ny = y + dy[k];
                int nx = x + dx[k];

                if (ny < 0 || ny >= h || nx < 0 || nx >= w) {
                    boundary++;
                    continue;
                }

                int nidx = ny * w + nx;
                if (grid[nidx] != sym) {
                    boundary++;
                    continue;
                }

                if (!visited[nidx]) {
                    visited[nidx] = 1;
                    stack[top++] = nidx;
                }
            }
        }

        total_score += area * (area - 1) - boundary;
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_region_stride_score(const char *grid, int h, int w, char sym, unsigned char *visited,
                                   int *stack, int stack_capacity)
{
    if (!grid || !visited || !stack || h <= 0 || w <= 0) {
        return 0;
    }

    int cells = h * w;
    if (stack_capacity < cells) {
        return -1;
    }

    for (int i = 0; i < cells;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(cells - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(visited + i), vz, vl);
        i += (int)vl;
    }

    const int dy[4] = {-1, 1, 0, 0};
    const int dx[4] = {0, 0, -1, 1};
    int total_score = 0;

    for (int seed = 0; seed < cells; ++seed) {
        if (visited[seed] || grid[seed] != sym) {
            continue;
        }

        int top = 0;
        int area = 0;
        int boundary = 0;
        stack[top++] = seed;
        visited[seed] = 1;

        while (top > 0) {
            int idx = stack[--top];
            int y = idx / w;
            int x = idx - y * w;
            area++;

            for (int k = 0; k < 4; ++k) {
                int ny = y + dy[k];
                int nx = x + dx[k];

                if (ny < 0 || ny >= h || nx < 0 || nx >= w) {
                    boundary++;
                    continue;
                }

                int nidx = ny * w + nx;
                if (grid[nidx] != sym) {
                    boundary++;
                    continue;
                }

                if (!visited[nidx]) {
                    visited[nidx] = 1;
                    stack[top++] = nidx;
                }
            }
        }

        total_score += area * (area - 1) - boundary;
    }

    return total_score;
}
