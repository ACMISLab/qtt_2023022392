/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0628
 * Dataset record id: teacher::codenet_02328d44eca9417e_simple_seed::grounded_direct_v1
 * sample_id: codenet_02328d44eca9417e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int update_board_window(int *board, int cols, int i, int ans_head, int ans_tail) {
    int score = board[i * cols + ans_head] * (ans_tail - ans_head);
    for (int j = i; j >= 0; --j) {
        int dst = j * cols;
        int src = (j - 1) * cols;
        for (int s = ans_head; s < ans_tail; ++s) {
            board[dst + s] = (j == 0) ? 0 : board[src + s];
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_board_window(int *board, int cols, int i, int ans_head, int ans_tail)
{
    int score = board[i * cols + ans_head] * (ans_tail - ans_head);
    int len = ans_tail - ans_head;
    if (len <= 0) {
        return score;
    }

    for (int j = i; j > 0; --j) {
        int *dstp = board + j * cols + ans_head;
        const int *srcp = board + (j - 1) * cols + ans_head;
        for (int s = 0; s < len;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - s));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(srcp + s), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dstp + s), v, vl);
            s += (int)vl;
        }
    }

    int *dst0 = board + ans_head;
    for (int s = 0; s < len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - s));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst0 + s), vz, vl);
        s += (int)vl;
    }

    return score;
}
