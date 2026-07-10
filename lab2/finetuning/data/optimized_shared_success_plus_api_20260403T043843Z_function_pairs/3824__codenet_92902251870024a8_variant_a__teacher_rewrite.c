/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3824
 * Dataset record id: teacher::codenet_92902251870024a8_variant_a::grounded_direct_v1
 * sample_id: codenet_92902251870024a8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int assess_and_mark_cell(int *board, int n, int row, int col, int stride, int *reduced_row_sum) {
    int conflicts = 0;
    int row_offset = row * n;
    int step = stride > 0 ? stride : 1;

    for (int c = 0; c <= col; ++c) {
        if (board[row_offset + c] == 1) {
            conflicts++;
        }
    }

    for (int r = row - 1, c = col - 1; r >= 0 && c >= 0; --r, --c) {
        if (board[r * n + c] == 1) {
            conflicts++;
        }
    }

    for (int r = row - 1, c = col + 1; r >= 0 && c < n; --r, ++c) {
        if (board[r * n + c] == 1) {
            conflicts++;
        }
    }

    if (conflicts == 0) {
        board[row_offset + col] = 1;
    } else if (board[row_offset + col] != 0) {
        board[row_offset + col] = 0;
    }

    int sum = 0;
    for (int c = 0; c < n; c += step) {
        int v = board[row_offset + c];
        if ((c & 1) == 0) {
            sum += v;
        } else {
            sum -= v;
        }
    }

    if (reduced_row_sum != 0) {
        *reduced_row_sum = sum;
    }

    return conflicts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int assess_and_mark_cell(int *board, int n, int row, int col, int stride, int *reduced_row_sum)
{
    int conflicts = 0;
    int row_offset = row * n;
    int step = stride > 0 ? stride : 1;

    for (int c = 0; c <= col; ++c) {
        if (board[row_offset + c] == 1) {
            conflicts++;
        }
    }

    for (int r = row - 1, c = col - 1; r >= 0 && c >= 0; --r, --c) {
        if (board[r * n + c] == 1) {
            conflicts++;
        }
    }

    for (int r = row - 1, c = col + 1; r >= 0 && c < n; --r, ++c) {
        if (board[r * n + c] == 1) {
            conflicts++;
        }
    }

    if (conflicts == 0) {
        board[row_offset + col] = 1;
    } else if (board[row_offset + col] != 0) {
        board[row_offset + col] = 0;
    }

    int sum = 0;
    int *row_ptr = board + row_offset;
    int count = (n + step - 1) / step;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    if (count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

        if ((size_t)count <= vlmax) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)row_ptr, byte_stride, vl);
            if ((step & 1) != 0) {
                vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
                vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
                vint32m1_t vpar = __riscv_vand_vx_i32m1(vid, 1, vl);
                vint32m1_t v2par = __riscv_vsll_vx_i32m1(vpar, 1, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vsign = __riscv_vsub_vv_i32m1(vone, v2par, vl);
                vs = __riscv_vmul_vv_i32m1(vs, vsign, vl);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vs, vzero, vl);
            sum = __riscv_vmv_x_s_i32m1_i32(vsum);
        } else {
            int i = 0;
            int chunk = (int)vlmax;
            int full = (count / chunk) * chunk;
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (; i < full; i += chunk) {
                size_t vl = vlmax;
                const int32_t *base = (const int32_t *)(row_ptr + (ptrdiff_t)i * (ptrdiff_t)step);
                vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                if ((step & 1) != 0) {
                    vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
                    vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
                    vint32m1_t vj = __riscv_vadd_vx_i32m1(vid, i, vl);
                    vint32m1_t vpar = __riscv_vand_vx_i32m1(vj, 1, vl);
                    vint32m1_t v2par = __riscv_vsll_vx_i32m1(vpar, 1, vl);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t vsign = __riscv_vsub_vv_i32m1(vone, v2par, vl);
                    vs = __riscv_vmul_vv_i32m1(vs, vsign, vl);
                }

                vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
            }

            {
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                sum = __riscv_vmv_x_s_i32m1_i32(vsum);
            }

            if ((step & 1) == 0) {
                for (; i < count; ++i) {
                    sum += row_ptr[i * step];
                }
            } else {
                for (; i < count; ++i) {
                    int v = row_ptr[i * step];
                    sum += (i & 1) == 0 ? v : -v;
                }
            }
        }
    }

    if (reduced_row_sum != 0) {
        *reduced_row_sum = sum;
    }

    return conflicts;
}
