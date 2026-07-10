/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3616
 * Dataset record id: teacher::codenet_8ac224d889cffa0f_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ac224d889cffa0f_simple_seed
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
int simple_seed(const int *restrict s, int n, int i) {
    int temp = 0;
    for (int j = i - 1; j >= 0; --j) {
        temp += s[j];
    }
    for (int j = n - 1; j >= i; --j) {
        temp += s[j];
    }
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict s, int n, int i)
{
    (void)i;

    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vacc = vzero;
    for (int idx = 0; idx < n; idx += (int)vlmax) {
        const size_t rem = (size_t)(n - idx);
        const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

        vint32m1_t v = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(s + idx), vlmax);
        v = __riscv_vmerge_vvm_i32m1(vzero, v, mask, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int temp = 0;
    __riscv_vse32_v_i32m1((int32_t *)&temp, red, 1);
    return temp;
}
