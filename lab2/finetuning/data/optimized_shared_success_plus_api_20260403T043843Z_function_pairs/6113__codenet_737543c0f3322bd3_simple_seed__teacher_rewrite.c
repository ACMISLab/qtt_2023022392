/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6113
 * Dataset record id: teacher::codenet_737543c0f3322bd3_simple_seed::whitelist_strict_v1
 * sample_id: codenet_737543c0f3322bd3_simple_seed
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
void mv(int *restrict t, int H) {
    for (int c = 0; c < H; ++c) {
        for (int j = 0; j < 5; ++j) {
            for (int i = H - 2; i >= 0; --i) {
                int idx = i * 5 + j;
                int below = idx + 5;
                int a = t[idx];
                int b = t[below];
                int move = (b == 0);
                t[idx] = move ? b : a;
                t[below] = move ? a : b;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mv(int *restrict t, int H)
{
    if (H <= 1) return;

    size_t vl = __riscv_vsetvl_e32m2(5);
    int vcols = (int)vl;
    if (vcols > 5) vcols = 5;
    if (vcols < 0) vcols = 0;

    for (int c = 0; c < H; ++c) {
        for (int i = H - 2; i >= 0; --i) {
            int32_t *top = (int32_t *)(t + i * 5);
            int32_t *bot = (int32_t *)(t + (i + 1) * 5);

            if (vcols > 0) {
                vint32m2_t vtop = __riscv_vle32_v_i32m2((const int32_t *)top, vl);
                vint32m2_t vbot = __riscv_vle32_v_i32m2((const int32_t *)bot, vl);

                vbool16_t m_move = __riscv_vmseq_vx_i32m2_b16(vbot, 0, vl);
                vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);

                vint32m2_t vnew_top = __riscv_vmerge_vvm_i32m2(vtop, vzero, m_move, vl);
                vint32m2_t vnew_bot = __riscv_vmerge_vvm_i32m2(vbot, vtop, m_move, vl);

                __riscv_vse32_v_i32m2(top, vnew_top, vl);
                __riscv_vse32_v_i32m2(bot, vnew_bot, vl);
            }

            for (int j = vcols; j < 5; ++j) {
                int b = bot[j];
                if (b == 0) {
                    int a = top[j];
                    top[j] = 0;
                    bot[j] = a;
                }
            }
        }
    }
}
