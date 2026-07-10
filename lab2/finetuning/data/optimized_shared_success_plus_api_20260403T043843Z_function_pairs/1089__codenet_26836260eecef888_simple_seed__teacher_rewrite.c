/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1089
 * Dataset record id: teacher::codenet_26836260eecef888_simple_seed::grounded_direct_v1
 * sample_id: codenet_26836260eecef888_simple_seed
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
void simple_seed_kernel(const int *in, int *out, int n, int y, int m, int d) {
    int base = d - 1;
    if (y % 3) {
        while (m > 1) {
            if (((m - 1) % 2) == 1) {
                base += 20;
            } else {
                base += 19;
            }
            m--;
        }
    } else {
        base += (m - 1) * 20;
    }
    int i = 0;
    while (i < n) {
        out[i] = in[i] + base;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_kernel(const int *in, int *out, int n, int y, int m, int d)
{
    int base = d - 1;
    if (y % 3) {
        if (m > 1) {
            base += (m - 1) * 19 + (m / 2);
        }
    } else {
        base += (m - 1) * 20;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in + i), vl);
        vint32m1_t vout = __riscv_vadd_vx_i32m1(vin, (int32_t)base, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        i += (int)vl;
    }
}
