/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0919
 * Dataset record id: teacher::codenet_1ba879b96b2a49b1_simple_seed::grounded_direct_v1
 * sample_id: codenet_1ba879b96b2a49b1_simple_seed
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
int accumulate_checked_cells(int W, int H, char board[W][H], int (*checked)(int, int)) {
    int n = 0;
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            if (board[i][j] == '@') {
                n += checked(i, j);
            }
        }
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_checked_cells(int W, int H, char board[W][H], int (*checked)(int, int))
{
    int n = 0;

    for (int i = 0; i < W; ++i) {
        const unsigned char *row = (const unsigned char *)board[i];
        int j = 0;
        while (j < H) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(H - j));
            vuint8m8_t v = __riscv_vle8_v_u8m8(row + j, vl);
            vbool1_t m_at = __riscv_vmseq_vx_u8m8_b1(v, (unsigned char)'@', vl);
            for (;;) {
                long idx = __riscv_vfirst_m_b1(m_at, vl);
                if (idx < 0) {
                    break;
                }
                n += checked(i, j + (int)idx);
                vbool1_t m_first = __riscv_vmsof_m_b1(m_at, vl);
                m_at = __riscv_vmxor_mm_b1(m_at, m_first, vl);
            }
            j += (int)vl;
        }
    }

    return n;
}
