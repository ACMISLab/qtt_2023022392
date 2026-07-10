/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1014
 * Dataset record id: teacher::codenet_23a51a18f5ffdabd_simple_seed::grounded_direct_v1
 * sample_id: codenet_23a51a18f5ffdabd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int solve(int i, int C, int R, const int *tmp) {
    int res = 0;
    for (int idx = 0; idx < C * R; idx++) {
        int j = idx / R;
        if ((i >> j) & 1) {
            res += tmp[idx];
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int i, int C, int R, const int *tmp)
{
    int res = 0;

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);

    for (int j = 0; j < C; j++) {
        if ((i >> j) & 1) {
            int base = j * R;
            const int32_t *p = (const int32_t *)(tmp + base);
            size_t remaining = (size_t)R;
            size_t vlmax = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m8(remaining);
                vint32m8_t v = __riscv_vle32_v_i32m8(p, vl);
                vacc = __riscv_vadd_vv_i32m8(vacc, v, vl);
                p += (ptrdiff_t)vl;
                remaining -= vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vacc, vzero, vlmax);
            int32_t sum_val;
            __riscv_vse32_v_i32m1(&sum_val, vred, vl1);
            res += (int)sum_val;
        }
    }

    return res;
}
