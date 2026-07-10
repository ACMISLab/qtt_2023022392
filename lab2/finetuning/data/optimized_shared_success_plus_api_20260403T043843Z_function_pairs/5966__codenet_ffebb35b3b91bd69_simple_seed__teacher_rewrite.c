/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5966
 * Dataset record id: teacher::codenet_ffebb35b3b91bd69_simple_seed::grounded_direct_v1
 * sample_id: codenet_ffebb35b3b91bd69_simple_seed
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
int checkLine(int *restrict stone_line) {
    int point = 0;
    int chain = 0;
    int run_end = -1;
    int run_chain = -1;

    for (int i = 0; i < 4; ++i) {
        int eq = (stone_line[i] == stone_line[i + 1]);
        int end_hit = (!eq && chain > 1 && run_end < 0);
        run_end = end_hit ? i : run_end;
        run_chain = end_hit ? chain : run_chain;
        chain = eq ? (chain + 1) : 0;
    }

    if (run_end < 0 && chain > 1) {
        run_end = 4;
        run_chain = chain;
    }

    if (run_end >= 0) {
        int start = run_end - run_chain;
        for (int i = start; i <= run_end; ++i) {
            point += stone_line[i];
            stone_line[i] = 0;
        }
    }

    return point;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int checkLine(int *restrict stone_line)
{
    int point = 0;
    int chain = 0;
    int run_end = -1;
    int run_chain = -1;

    for (int i = 0; i < 4; ++i) {
        int eq = (stone_line[i] == stone_line[i + 1]);
        int end_hit = (!eq && chain > 1 && run_end < 0);
        run_end = end_hit ? i : run_end;
        run_chain = end_hit ? chain : run_chain;
        chain = eq ? (chain + 1) : 0;
    }

    if (run_end < 0 && chain > 1) {
        run_end = 4;
        run_chain = chain;
    }

    if (run_end >= 0) {
        int start = run_end - run_chain;
        const size_t len = (size_t)(run_end - start + 1);
        const size_t vl = __riscv_vsetvl_e32m2(len);

        const vint32m2_t v = __riscv_vle32_v_i32m2((const int32_t *)(stone_line + start), vl);
        const vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, 1);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m2_i32m1(v, vacc, vl);

        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, 1);
        point += (int)tmp;

        const vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);
        __riscv_vse32_v_i32m2((int32_t *)(stone_line + start), vzero, vl);
    }

    return point;
}
