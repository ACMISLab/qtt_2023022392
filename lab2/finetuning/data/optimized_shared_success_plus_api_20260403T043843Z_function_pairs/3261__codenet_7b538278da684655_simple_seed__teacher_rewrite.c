/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3261
 * Dataset record id: teacher::codenet_7b538278da684655_simple_seed::grounded_direct_v1
 * sample_id: codenet_7b538278da684655_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int has_horizontal_match3(const int *restrict board, int w, int y, int x)
{
    int right = x;
    int row = y * w;
    while (right + 1 < w && board[row + right + 1] == board[row + right])
    {
        ++right;
    }
    return (right - x + 1 >= 3) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_horizontal_match3(const int *restrict board, int w, int y, int x)
{
    int row = y * w;
    const int32_t v0 = (int32_t)board[row + x];

    int idx = x + 1;
    while (idx < w) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(w - idx));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(board + row + idx), vl);
        vbool8_t m = __riscv_vmsne_vx_i32m4_b8(v, v0, vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first < 0) {
            idx += (int)vl;
        } else {
            idx += (int)first;
            break;
        }
    }

    int right = idx - 1;
    return (right - x + 1 >= 3) ? 1 : 0;
}
