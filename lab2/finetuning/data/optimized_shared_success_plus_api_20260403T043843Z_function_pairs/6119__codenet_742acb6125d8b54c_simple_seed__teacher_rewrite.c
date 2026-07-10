/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6119
 * Dataset record id: teacher::codenet_742acb6125d8b54c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_742acb6125d8b54c_simple_seed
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
int simple_seed_maximum_pair_sum(const int *restrict tax_x, const int *restrict tax_y, int S) {
    int maximum = 0;
    for (int i = 1; i < S; ++i) {
        const int xi = tax_x[i];
        const int yi = tax_y[i];
        for (int j = 1; j < S; ++j) {
            const int matched = (xi + tax_x[j] == S);
            const int candidate = yi + tax_y[j];
            maximum = (matched && candidate > maximum) ? candidate : maximum;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_maximum_pair_sum(const int *restrict tax_x, const int *restrict tax_y, int S) {
    if (S <= 1) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < S; ++i) {
        const int xi = tax_x[i];
        const int yi = tax_y[i];

        for (size_t j = 1; j < (size_t)S;) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)S - j);
            const vint32m1_t vx = __riscv_vle32_v_i32m1(tax_x + j, vl);
            const vint32m1_t vy = __riscv_vle32_v_i32m1(tax_y + j, vl);

            const vint32m1_t vsum = __riscv_vadd_vx_i32m1(vx, xi, vl);
            const vbool32_t mmatch = __riscv_vmseq_vx_i32m1_b32(vsum, S, vl);
            const vint32m1_t vcand = __riscv_vadd_vx_i32m1(vy, yi, vl);

            vmax = __riscv_vmax_vv_i32m1_m(mmatch, vmax, vcand, vl);
            j += vl;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
