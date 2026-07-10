/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6698
 * Dataset record id: teacher::codenet_2b1c07b2fcd3485d_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b1c07b2fcd3485d_simple_seed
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
void change(int x, int *str, int n) {
    int i;
    for (i = 0; i < n; ++i) {
        str[i] = 0;
    }
    for (i = 0; x > 0 && i < n; ++i) {
        str[i] = x % 2;
        x = x / 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void change(int x, int *str, int n)
{
    size_t i = 0;
    size_t nsz = (n <= 0) ? 0u : (size_t)n;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i + vlmax <= nsz; i += vlmax) {
        __riscv_vse32_v_i32m1((int32_t *)(str + i), vz, vlmax);
    }
    if (i < nsz) {
        size_t vl = __riscv_vsetvl_e32m1(nsz - i);
        __riscv_vse32_v_i32m1((int32_t *)(str + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
    }

    for (int k = 0; x > 0 && k < n; ++k) {
        str[k] = x % 2;
        x = x / 2;
    }
}
