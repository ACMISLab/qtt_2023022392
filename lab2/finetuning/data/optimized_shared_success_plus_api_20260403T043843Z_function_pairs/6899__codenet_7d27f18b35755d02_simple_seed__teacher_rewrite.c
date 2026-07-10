/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6899
 * Dataset record id: teacher::codenet_7d27f18b35755d02_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d27f18b35755d02_simple_seed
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
int simple_seed(int *restrict stone_line, int point) {
    int chain = 0;
    for (int i = 0; i < 4; ++i) {
        if (chain > 1 && stone_line[i] != stone_line[i + 1]) {
            for (; chain >= 0; --chain) {
                point += stone_line[i - chain];
                stone_line[i - chain] = 0;
            }
            return point;
        } else if (stone_line[i] == stone_line[i + 1]) {
            ++chain;
        }
    }
    return point;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict stone_line, int point)
{
    int chain = 0;
    for (int i = 0; i < 4; ++i) {
        int a = stone_line[i];
        int b = stone_line[i + 1];

        if (chain > 1 && a != b) {
            int start = i - chain;
            int count = chain + 1;

            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t v = __riscv_vle32_v_i32m1(stone_line + start, vl);

            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(v, v0, vl);
            int sum = __riscv_vmv_x_s_i32m1_i32(vred);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(stone_line + start, vzero, vl);

            point += sum;
            return point;
        } else if (a == b) {
            ++chain;
        }
    }
    return point;
}
