/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4322
 * Dataset record id: teacher::codenet_a560fd1d11a0e444_simple_seed::grounded_direct_v1
 * sample_id: codenet_a560fd1d11a0e444_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int mark_prime_like_mod6(const int *values, int *flags, int n){
    int count = 0;
    for(int i = 0; i < n; ++i){
        int v = values[i];
        int f = (v > 3) && (v % 2 != 0) && (v % 3 != 0);
        flags[i] = f;
        count += f;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_like_mod6(const int *values, int *flags, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t i = 0;
    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_u);

    vint32m1_t count_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i + vlmax <= n_u; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vlmax);

        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(v, 4, vlmax);

        vint32m1_t low = __riscv_vand_vx_i32m1(v, 1, vlmax);
        m = __riscv_vmand_mm_b32(m, __riscv_vmsne_vx_i32m1_b32(low, 0, vlmax), vlmax);

        vint32m1_t rem3 = __riscv_vrem_vx_i32m1(v, 3, vlmax);
        m = __riscv_vmand_mm_b32(m, __riscv_vmsne_vx_i32m1_b32(rem3, 0, vlmax), vlmax);

        const vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), zeros, vlmax);

        const vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vlmax);
        __riscv_vse32_v_i32m1_m(m, (int32_t *)(flags + i), ones, vlmax);

        count_acc = __riscv_vadd_vx_i32m1_m(m, count_acc, 1, vlmax);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(count_acc, vzero, vlmax);
    int count = __riscv_vmv_x_s_i32m1_i32(red);

    for (; i < n_u; ++i) {
        int v = values[i];
        int f = (v > 3) && ((v & 1) != 0) && (v % 3 != 0);
        flags[i] = f;
        count += f;
    }

    return count;
}
