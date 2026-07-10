/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5934
 * Dataset record id: teacher::codenet_fdf7b4f564cfa37a_simple_seed::grounded_direct_v1
 * sample_id: codenet_fdf7b4f564cfa37a_simple_seed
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
int simple_seed(int *s, int c, int step) {
    int keep = 0;
    int flip = 0;
    int base = step * c;
    for (int j = 0; j < c; j++) {
        int v = s[base + j] & 1;
        keep += v;
        flip += (v + 1) & 1;
    }
    return keep > flip ? keep : flip;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *s, int c, int step) {
    if (c <= 0) {
        return 0;
    }

    const int base = step * c;
    const size_t n = (size_t)c;

    const size_t vl_acc = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    size_t j = 0;
    while (j < n) {
        const size_t vl = __riscv_vsetvl_e32m1(n - j);
        const vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(s + base + (int)j), vl);
        const vint32m1_t vlsb = __riscv_vand_vx_i32m1(vs, 1, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vlsb, vl);
        j += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_acc);
    int32_t keep32 = 0;
    __riscv_vse32_v_i32m1(&keep32, red, 1);

    const int keep = (int)keep32;
    const int flip = c - keep;
    return keep > flip ? keep : flip;
}
