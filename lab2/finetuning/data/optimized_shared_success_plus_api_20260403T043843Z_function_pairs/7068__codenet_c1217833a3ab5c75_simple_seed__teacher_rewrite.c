/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7068
 * Dataset record id: teacher::codenet_c1217833a3ab5c75_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1217833a3ab5c75_simple_seed
 * split: val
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
_Bool shift_board_rows_segment(int *restrict board, int width, int i, int ans_head, int ans_tail) {
    _Bool flag = 1;
    for (int j = i; j >= 1; --j) {
        int dst = j * width;
        int src = (j - 1) * width;
        for (int s = ans_head; s < ans_tail; ++s) {
            board[dst + s] = board[src + s];
        }
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool shift_board_rows_segment(int *restrict board, int width, int i, int ans_head, int ans_tail)
{
    if (i <= 0 || ans_tail <= ans_head) {
        return 1;
    }

    const int segment_len = ans_tail - ans_head;

    for (int j = i; j >= 1; --j) {
        int32_t *dstp = (int32_t *)(board + (j * width) + ans_head);
        const int32_t *srcp = (const int32_t *)(board + ((j - 1) * width) + ans_head);

        int s = 0;
        while (s < segment_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(segment_len - s));
            vint32m1_t v = __riscv_vle32_v_i32m1(srcp + s, vl);
            __riscv_vse32_v_i32m1(dstp + s, v, vl);
            s += (int)vl;
        }
    }

    return 1;
}
