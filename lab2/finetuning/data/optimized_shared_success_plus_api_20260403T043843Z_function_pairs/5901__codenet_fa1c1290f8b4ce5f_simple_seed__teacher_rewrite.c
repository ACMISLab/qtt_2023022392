/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5901
 * Dataset record id: teacher::codenet_fa1c1290f8b4ce5f_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa1c1290f8b4ce5f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int drop_column_cells(int h, int w, int j, int *restrict board) {
    int isUpdate = 0;
    for (int i = h - 1; i >= 0; --i) {
        int cur = i * w + j;
        int can_move = (board[cur] != -1) && (i != h - 1) && (board[(i + 1) * w + j] == -1);
        if (can_move) {
            int k = i + 1;
            while (k < h && board[k * w + j] == -1) {
                isUpdate = 1;
                board[k * w + j] = board[(k - 1) * w + j];
                board[(k - 1) * w + j] = -1;
                ++k;
            }
        }
    }
    return isUpdate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int drop_column_cells(int h, int w, int j, int *restrict board)
{
    int isUpdate = 0;
    if (h <= 0)
        return 0;

    int32_t tmp[h];
    {
        ptrdiff_t stride = (ptrdiff_t)w * (ptrdiff_t)sizeof(int);
        int i = 0;
        while (i < h) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - i));
            const int32_t *base = (const int32_t *)(board + (ptrdiff_t)i * (ptrdiff_t)w + j);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride, vl);
            __riscv_vse32_v_i32m1(tmp + i, v, vl);
            i += (int)vl;
        }
    }

    int write_end = h;
    int i = h - 1;
    while (i >= 0) {
        while (i >= 0 && tmp[i] == -1) --i;
        if (i < 0) break;

        int block_end = i;
        while (i >= 0 && tmp[i] != -1) --i;
        int block_start = i + 1;

        int block_len = block_end - block_start + 1;
        int new_start = write_end - block_len;

        if (new_start != block_start) {
            isUpdate = 1;
            int remaining = block_len;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                remaining -= (int)vl;
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + block_start + remaining), vl);
                __riscv_vse32_v_i32m1((int32_t *)(tmp + new_start + remaining), v, vl);
            }
        }

        write_end = new_start;
    }

    {
        int left = write_end;
        int pos = 0;
        while (left > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)left);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(tmp + pos), vneg1, vl);
            pos += (int)vl;
            left -= (int)vl;
        }
    }

    {
        ptrdiff_t stride = (ptrdiff_t)w * (ptrdiff_t)sizeof(int);
        int r = 0;
        while (r < h) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - r));
            vint32m1_t v = __riscv_vle32_v_i32m1(tmp + r, vl);
            int32_t *base = (int32_t *)(board + (ptrdiff_t)r * (ptrdiff_t)w + j);
            __riscv_vsse32_v_i32m1(base, stride, v, vl);
            r += (int)vl;
        }
    }

    return isUpdate;
}
