/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6189
 * Dataset record id: teacher::codenet_a8d80f3dddcae24b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a8d80f3dddcae24b_simple_seed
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
void run_all_dijekstra(int k, int d[k][k], void (*dijekstra)(int)) {
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) {
            d[i][j] = 2147483647 / 3;
        }
    }
    for (int i = 0; i < k; i++) {
        dijekstra(i);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void run_all_dijekstra(int k, int d[k][k], void (*dijekstra)(int))
{
    const int32_t init = 2147483647 / 3;
    const size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);
    const vint32m8_t vinit = __riscv_vmv_v_x_i32m8(init, vlmax);

    for (int i = 0; i < k; i++) {
        int j = 0;
        while (j < k) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(k - j));
            __riscv_vse32_v_i32m8((int32_t *)&d[i][j], vinit, vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < k; i++) {
        dijekstra(i);
    }
}
