/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7257
 * Dataset record id: teacher::codenet_3546bf48acead05d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3546bf48acead05d_simple_seed
 * split: test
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
int apply_move(char cmd, int *restrict state, int nowx, int nowy, int step) {
    int mask;
    switch (cmd) {
        case 'S':
            mask = ~(04000000 >> nowx);
            for (int j = 0; j < step; ++j) {
                --nowy;
                state[nowy] = state[nowy] & mask;
            }
            break;
        case 'E':
            break;
        default:
            break;
    }
    return nowy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_move(char cmd, int *restrict state, int nowx, int nowy, int step)
{
    int mask;
    switch (cmd) {
        case 'S': {
            mask = ~(04000000 >> nowx);
            if (step > 0) {
                int start = nowy - step;
                int count = step;
                int32_t *base = (int32_t *)state + start;
                int32_t m = (int32_t)mask;

                for (int i = 0; i < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + i), vl);
                    v = __riscv_vand_vx_i32m1(v, m, vl);
                    __riscv_vse32_v_i32m1(base + i, v, vl);
                    i += (int)vl;
                }

                nowy = start;
            }
            break;
        }
        case 'E':
            break;
        default:
            break;
    }
    return nowy;
}
