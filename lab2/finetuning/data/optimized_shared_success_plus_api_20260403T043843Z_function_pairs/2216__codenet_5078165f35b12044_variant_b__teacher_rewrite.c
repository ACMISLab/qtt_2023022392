/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2216
 * Dataset record id: teacher::codenet_5078165f35b12044_variant_b::grounded_direct_v1
 * sample_id: codenet_5078165f35b12044_variant_b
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
void lattice_neighbor_sieve(int rows, int cols, const int matrix[rows][cols], int accum[rows][cols], unsigned char active[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            accum[r][c] = 0;
            active[r][c] = (matrix[r][c] != 0) ? 1u : 0u;
        }
    }

    int total = rows * cols;
    for (int idx = 1; idx < total; ++idx) {
        int r = idx / cols;
        int c = idx - r * cols;

        if (!active[r][c]) {
            continue;
        }

        int val = matrix[r][c];
        if (val == 0) {
            continue;
        }

        for (int nr = r - 1; nr <= r + 1; ++nr) {
            if ((unsigned)nr >= (unsigned)rows) {
                continue;
            }
            for (int nc = c - 1; nc <= c + 1; ++nc) {
                if ((unsigned)nc < (unsigned)cols) {
                    accum[nr][nc] += val;
                }
            }
        }

        for (int j = idx + idx; j < total; j += idx) {
            int mr = j / cols;
            int mc = j - mr * cols;
            active[mr][mc] = 0u;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 1; c < cols; ++c) {
            accum[r][c] += accum[r][c - 1];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void lattice_neighbor_sieve(int rows, int cols, const int matrix[rows][cols], int accum[rows][cols], unsigned char active[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *acc_row = accum[r];
        size_t c = 0;
        while (c < (size_t)cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)cols - c);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(acc_row + c), vzero, vl);
            c += vl;
        }

        for (int cc = 0; cc < cols; ++cc) {
            active[r][cc] = (matrix[r][cc] != 0) ? 1u : 0u;
        }
    }

    int total = rows * cols;
    const int *matrix1d = &matrix[0][0];
    unsigned char *active1d = &active[0][0];
    int r = 1 / cols;
    int c = 1 - r * cols;
    for (int idx = 1; idx < total; ++idx) {
        if (!active1d[idx]) {
            if (++c == cols) {
                c = 0;
                ++r;
            }
            continue;
        }

        int val = matrix1d[idx];
        if (val == 0) {
            if (++c == cols) {
                c = 0;
                ++r;
            }
            continue;
        }

        for (int nr = r - 1; nr <= r + 1; ++nr) {
            if ((unsigned)nr >= (unsigned)rows) {
                continue;
            }
            for (int nc = c - 1; nc <= c + 1; ++nc) {
                if ((unsigned)nc < (unsigned)cols) {
                    accum[nr][nc] += val;
                }
            }
        }

        int start = idx + idx;
        if (start < total) {
            int count = (total - 1 - start) / idx + 1;
            ptrdiff_t stride = (ptrdiff_t)idx;
            for (int done = 0; done < count;) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(count - done));
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(active1d + start + done * idx), stride, vz, vl);
                done += (int)vl;
            }
        }

        if (++c == cols) {
            c = 0;
            ++r;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 1; c < cols; ++c) {
            accum[r][c] += accum[r][c - 1];
        }
    }
}
