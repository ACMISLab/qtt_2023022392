/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3877
 * Dataset record id: teacher::codenet_945a2463d48f3f4c_variant_b::grounded_direct_v1
 * sample_id: codenet_945a2463d48f3f4c_variant_b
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
int region_block_scan_score(const char *grid, int h, int w, char cc, int *visited, int *stack, int stack_capacity) {
    if (!grid || !visited || !stack || h <= 0 || w <= 0 || stack_capacity <= 0) {
        return -1;
    }

    int total = h * w;
    for (int i = 0; i < total; ++i) {
        visited[i] = 0;
    }

    const int dy[4] = {-1, 1, 0, 0};
    const int dx[4] = {0, 0, -1, 1};

    int best_score = 0;
    for (int by = 0; by < h; by += 8) {
        int y_end = by + 8;
        if (y_end > h) {
            y_end = h;
        }

        for (int bx = 0; bx < w; bx += 8) {
            int x_end = bx + 8;
            if (x_end > w) {
                x_end = w;
            }

            for (int y = by; y < y_end; ++y) {
                for (int x = bx; x < x_end; ++x) {
                    int start = y * w + x;
                    if (visited[start] || grid[start] != cc) {
                        continue;
                    }

                    int top = 0;
                    visited[start] = 1;
                    stack[top++] = start;

                    int area = 0;
                    int boundary = 0;

                    while (top > 0) {
                        int cur = stack[--top];
                        int cy = cur / w;
                        int cx = cur - cy * w;
                        area++;

                        for (int k = 0; k < 4; ++k) {
                            int ny = cy + dy[k];
                            int nx = cx + dx[k];

                            if (ny < 0 || ny >= h || nx < 0 || nx >= w) {
                                boundary++;
                                continue;
                            }

                            int nidx = ny * w + nx;
                            if (grid[nidx] != cc) {
                                boundary++;
                                continue;
                            }

                            if (!visited[nidx]) {
                                if (top >= stack_capacity) {
                                    return -1;
                                }
                                visited[nidx] = 1;
                                stack[top++] = nidx;
                            }
                        }
                    }

                    int score = area * 3 + boundary;
                    if (score > best_score) {
                        best_score = score;
                    }
                }
            }
        }
    }

    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int region_block_scan_score(const char *grid, int h, int w, char cc, int *visited, int *stack, int stack_capacity)
{
    if (!grid || !visited || !stack || h <= 0 || w <= 0 || stack_capacity <= 0) {
        return -1;
    }

    int total = h * w;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(visited + i), vzero, vl);
        i += (int)vl;
    }

    const int dy[4] = {-1, 1, 0, 0};
    const int dx[4] = {0, 0, -1, 1};

    int best_score = 0;
    for (int by = 0; by < h; by += 8) {
        int y_end = by + 8;
        if (y_end > h) {
            y_end = h;
        }

        for (int bx = 0; bx < w; bx += 8) {
            int x_end = bx + 8;
            if (x_end > w) {
                x_end = w;
            }

            for (int y = by; y < y_end; ++y) {
                for (int x = bx; x < x_end; ++x) {
                    int start = y * w + x;
                    if (visited[start] || grid[start] != cc) {
                        continue;
                    }

                    int top = 0;
                    visited[start] = 1;
                    stack[top++] = start;

                    int area = 0;
                    int boundary = 0;

                    while (top > 0) {
                        int cur = stack[--top];
                        int cy = cur / w;
                        int cx = cur - cy * w;
                        area++;

                        for (int k = 0; k < 4; ++k) {
                            int ny = cy + dy[k];
                            int nx = cx + dx[k];

                            if (ny < 0 || ny >= h || nx < 0 || nx >= w) {
                                boundary++;
                                continue;
                            }

                            int nidx = ny * w + nx;
                            if (grid[nidx] != cc) {
                                boundary++;
                                continue;
                            }

                            if (!visited[nidx]) {
                                if (top >= stack_capacity) {
                                    return -1;
                                }
                                visited[nidx] = 1;
                                stack[top++] = nidx;
                            }
                        }
                    }

                    int score = area * 3 + boundary;
                    if (score > best_score) {
                        best_score = score;
                    }
                }
            }
        }
    }

    return best_score;
}
