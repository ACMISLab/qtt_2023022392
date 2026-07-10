/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3473
 * Dataset record id: teacher::codenet_83f48296756d916c_variant_b::grounded_direct_v1
 * sample_id: codenet_83f48296756d916c_variant_b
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
void prime_window_block_accumulate(int limit, int rows, int cols,
                                   const int src[rows][cols],
                                   int dst[rows][cols],
                                   unsigned char *vis) {
    if (src == 0 || dst == 0 || vis == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (limit < 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                dst[r][c] = 0;
            }
        }
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    for (int i = 2; i * i <= limit; ++i) {
        if (vis[i] == 0) {
            for (int j = i * i; j <= limit; j += i) {
                vis[j] = 1;
            }
        }
    }

    const int block_h = 3;
    const int block_w = 4;

    for (int rb = 0; rb < rows; rb += block_h) {
        int r_stop = rb + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        for (int cb = 0; cb < cols; cb += block_w) {
            int c_stop = cb + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            for (int r = rb; r < r_stop; ++r) {
                for (int c = cb; c < c_stop; ++c) {
                    int acc = 0;
                    int hit = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            int v = src[nr][nc];
                            int idx = (v >= 0) ? v : -v;
                            if (idx <= limit && vis[idx] == 0) {
                                acc += v;
                                ++hit;
                            }
                        }
                    }

                    dst[r][c] = (hit > 0) ? acc : src[r][c];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_window_block_accumulate(int limit, int rows, int cols, const int src[rows][cols], int dst[rows][cols], unsigned char *vis)
{
    if (src == 0 || dst == 0 || vis == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (limit < 2) {
        for (int r = 0; r < rows; ++r) {
            int32_t *row = (int32_t *)&dst[r][0];
            size_t c = 0;
            size_t n = (size_t)cols;
            while (c < n) {
                size_t vl = __riscv_vsetvl_e32m8(n - c);
                vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
                __riscv_vse32_v_i32m8(row + c, vzero, vl);
                c += vl;
            }
        }
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    for (int i = 2; i * i <= limit; ++i) {
        if (vis[i] == 0) {
            for (int j = i * i; j <= limit; j += i) {
                vis[j] = 1;
            }
        }
    }

    const int block_h = 3;
    const int block_w = 4;

    for (int rb = 0; rb < rows; rb += block_h) {
        int r_stop = rb + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        for (int cb = 0; cb < cols; cb += block_w) {
            int c_stop = cb + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            for (int r = rb; r < r_stop; ++r) {
                for (int c = cb; c < c_stop; ++c) {
                    int acc = 0;
                    int hit = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            int v = src[nr][nc];
                            int idx = (v >= 0) ? v : -v;
                            if (idx <= limit && vis[idx] == 0) {
                                acc += v;
                                ++hit;
                            }
                        }
                    }

                    dst[r][c] = (hit > 0) ? acc : src[r][c];
                }
            }
        }
    }
}
