/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0827
 * Dataset record id: teacher::codenet_12d51e9589ad1d7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_12d51e9589ad1d7a_simple_seed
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
void init_dist(int d[11][11]) {
    for (int i = 0; i < 11; i++) {
        for (int j = 0; j < 11; j++) {
            d[i][j] = (i == j) ? 0 : 1000000000;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist(int d[11][11])
{
    const int32_t inf = 1000000000;

    for (int i = 0; i < 11; i++) {
        int32_t *row = (int32_t *)d[i];
        size_t vl = __riscv_vsetvl_e32m1(11);
        vint32m1_t v = __riscv_vmv_v_x_i32m1(inf, vl);
        __riscv_vse32_v_i32m1(row, v, vl);
        size_t j = vl;
        while (j < 11) {
            size_t vl2 = __riscv_vsetvl_e32m1((size_t)(11 - j));
            vint32m1_t v2 = __riscv_vmv_v_x_i32m1(inf, vl2);
            __riscv_vse32_v_i32m1(row + j, v2, vl2);
            j += vl2;
        }

        row[i] = 0;
    }
}
