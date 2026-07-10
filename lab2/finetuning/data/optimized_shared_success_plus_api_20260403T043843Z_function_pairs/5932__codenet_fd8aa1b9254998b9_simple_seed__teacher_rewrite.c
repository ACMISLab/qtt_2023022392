/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5932
 * Dataset record id: teacher::codenet_fd8aa1b9254998b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_fd8aa1b9254998b9_simple_seed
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
int count_row_ones(const int *osenbei, int row, int C) {
    int res = 0;
    for (int i = 0; i < C; i++) {
        if (osenbei[row * C + i]) res++;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_row_ones(const int *osenbei, int row, int C)
{
    if (C <= 0) {
        return 0;
    }

    const int base = row * C;
    const int32_t *p = (const int32_t *)(osenbei + base);
    const size_t n = (size_t)C;

    const size_t vl_acc = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    size_t i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1(n - i);
        const vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        const vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
        i += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_acc);
    int32_t res = 0;
    __riscv_vse32_v_i32m1(&res, red, 1);
    return (int)res;
}
