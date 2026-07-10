/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4704
 * Dataset record id: teacher::codenet_b6605a27ecf291c3_variant_a::grounded_direct_v1
 * sample_id: codenet_b6605a27ecf291c3_variant_a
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
long long flood_component_stride_reduce(unsigned char *grid, const int *weights, int rows, int cols, int start_row, int start_col, unsigned char target, unsigned char mark, int stride, int threshold, int *stack) {
    if (!grid || !weights || !stack || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (mark == target) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int start_idx = start_row * cols + start_col;
    if (grid[start_idx] != target) {
        return 0;
    }

    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };
    int top = 0;
    long long score = 0;

    stack[top++] = start_idx;
    grid[start_idx] = mark;

    while (top > 0) {
        int idx = stack[--top];
        int r = idx / cols;
        int c = idx - r * cols;
        int row_base = r * cols;
        int aligned_col = (c / stride) * stride;
        int aligned_idx = row_base + aligned_col;

        int w = weights[idx];
        int ref = weights[aligned_idx];
        if (w >= threshold) {
            score += (long long)w;
        } else if (w >= ref) {
            score += (long long)(w - ref);
        } else {
            score -= (long long)(ref - w);
        }

        for (int k = 0; k < 4; ++k) {
            int nr = r + dr[k];
            int nc = c + dc[k];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * cols + nc;
                if (grid[nidx] == target) {
                    grid[nidx] = mark;
                    stack[top++] = nidx;
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long flood_component_stride_reduce(unsigned char *grid, const int *weights, int rows, int cols, int start_row, int start_col, unsigned char target, unsigned char mark, int stride, int threshold, int *stack)
{
    if (!grid || !weights || !stack || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (mark == target) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int start_idx = start_row * cols + start_col;
    if (grid[start_idx] != target) {
        return 0;
    }

    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };
    int top = 0;
    long long score = 0;

    const size_t vlmax = __riscv_vsetvlmax_e64m8();
    const vuint64m8_t vid = __riscv_vid_v_u64m8(vlmax);
    const vint64m8_t vzero = __riscv_vmv_v_x_i64m8(0, vlmax);
    const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);

    stack[top++] = start_idx;
    grid[start_idx] = mark;

    while (top > 0) {
        int batch = top < 256 ? top : 256;
        int base = top - batch;
        int idx_buf[256];
        long long contrib_buf[256];

        for (int i = 0; i < batch; ++i) {
            idx_buf[i] = stack[base + i];
        }
        top = base;

        for (int i = 0; i < batch; ++i) {
            int idx = idx_buf[i];
            int r = idx / cols;
            int c = idx - r * cols;
            int row_base = r * cols;
            int aligned_col = (c / stride) * stride;
            int aligned_idx = row_base + aligned_col;

            int w = weights[idx];
            int ref = weights[aligned_idx];
            long long delta;
            if (w >= threshold) {
                delta = (long long)w;
            } else if (w >= ref) {
                delta = (long long)(w - ref);
            } else {
                delta = -(long long)(ref - w);
            }
            contrib_buf[i] = delta;

            for (int k = 0; k < 4; ++k) {
                int nr = r + dr[k];
                int nc = c + dc[k];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int nidx = nr * cols + nc;
                    if (grid[nidx] == target) {
                        grid[nidx] = mark;
                        stack[top++] = nidx;
                    }
                }
            }
        }

        vint64m8_t vacc = vzero;
        for (int i = 0; i < batch; i += (int)vlmax) {
            int rem = batch - i;
            int chunk = rem < (int)vlmax ? rem : (int)vlmax;
            vbool8_t m_active = __riscv_vmsltu_vx_u64m8_b8(vid, (uint64_t)chunk, vlmax);
            vint64m8_t vdelta =
                __riscv_vle64_v_i64m8_m(m_active, (const int64_t *)&contrib_buf[i], vlmax);
            vdelta = __riscv_vmerge_vvm_i64m8(vzero, vdelta, m_active, vlmax);
            vacc = __riscv_vadd_vv_i64m8(vacc, vdelta, vlmax);
        }
        const vint64m1_t vsum = __riscv_vredsum_vs_i64m8_i64m1(vacc, vzero1, vlmax);
        score += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    return score;
}
