/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4848
 * Dataset record id: teacher::codenet_bdcca9f5e395eddb_simple_seed::grounded_direct_v1
 * sample_id: codenet_bdcca9f5e395eddb_simple_seed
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
void settle_board_marks(int W, int H, char *board) {
    int n;
    int total = W * H;
    do {
        n = 0;
        for (int idx = 0; idx < total; ++idx) {
            if (board[idx] == '@') {
                board[idx] = '.';
                ++n;
            }
        }
    } while (n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settle_board_marks(int W, int H, char *board)
{
    int total = W * H;
    if (total <= 0) {
        return;
    }

    size_t i = 0;
    const size_t nbytes = (size_t)total;
    while (i < nbytes) {
        size_t vl = __riscv_vsetvl_e8m1(nbytes - i);
        vuint8m1_t vb = __riscv_vle8_v_u8m1((const uint8_t *)(board + i), vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vb, (uint8_t)'@', vl);
        vb = __riscv_vmerge_vxm_u8m1(vb, (uint8_t)'.', m, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(board + i), vb, vl);
        i += vl;
    }
}
