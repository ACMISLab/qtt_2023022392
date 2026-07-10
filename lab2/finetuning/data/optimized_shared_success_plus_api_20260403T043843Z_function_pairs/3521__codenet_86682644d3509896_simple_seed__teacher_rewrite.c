/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3521
 * Dataset record id: teacher::codenet_86682644d3509896_simple_seed::grounded_direct_v1
 * sample_id: codenet_86682644d3509896_simple_seed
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
void digit(int a, int l, int *restrict b) {
    int now = 0;
    int nowl = 0;
    for (int i = 0; i < 7; ++i) {
        b[i] = 0;
    }
    while (a > 0 && nowl < l) {
        int non_pos = (a <= 0);
        now = non_pos ? 0 : (a % 10);
        b[nowl] = now;
        a = non_pos ? a : (a / 10);
        ++nowl;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit(int a, int l, int *restrict b)
{
    int i = 0;
    while (i < 7) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(7 - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(b + i), vz, vl);
        i += (int)vl;
    }

    int nowl = 0;
    while (a > 0 && nowl < l) {
        b[nowl] = a % 10;
        a /= 10;
        ++nowl;
    }
}
