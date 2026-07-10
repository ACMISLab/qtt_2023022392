/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1106
 * Dataset record id: teacher::codenet_27401c7cc454dba8_simple_seed::grounded_direct_v1
 * sample_id: codenet_27401c7cc454dba8_simple_seed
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
int simple_seed(const int *a, int r, int c) {
    int ret = 0;
    for (int i = 0; i < c; ++i) {
        int sum = 0;
        for (int j = 0; j < r; ++j) {
            sum += a[j * c + i];
        }
        ret += (sum > r / 2) ? sum : (r - sum);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *a, int r, int c)
{
    if (r <= 0 || c <= 0) return 0;

    int32_t sums[c];

    for (size_t i = 0; i < (size_t)c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)c - i);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(&sums[i], vzero, vl);
        i += vl;
    }

    for (int j = 0; j < r; ++j) {
        const int32_t *row = (const int32_t *)(a + (size_t)j * (size_t)c);
        for (size_t i = 0; i < (size_t)c; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)c - i);
            vint32m1_t vsum = __riscv_vle32_v_i32m1(&sums[i], vl);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(&row[i], vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
            __riscv_vse32_v_i32m1(&sums[i], vsum, vl);
            i += vl;
        }
    }

    int half = r / 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t i = 0; i < (size_t)c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)c - i);
        vint32m1_t vsum = __riscv_vle32_v_i32m1(&sums[i], vl);
        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vsum, r, vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vsum, half, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vother, vsum, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);
        i += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
