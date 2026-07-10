/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2372
 * Dataset record id: teacher::codenet_561e7fa4bf4bdacf_simple_seed::grounded_direct_v1
 * sample_id: codenet_561e7fa4bf4bdacf_simple_seed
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
void init(int years[1000], int days[2][11]) {
    for (int i = 0; i < 1000; ++i) {
        years[i] = (i % 3 == 0) ? 200 : 195;
    }
    for (int i = 1; i <= 10; ++i) {
        days[0][i] = 20;
        days[1][i] = 20;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int years[1000], int days[2][11])
{
    int i = 0;
    while (i < 1000) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(1000 - i));
        vint32m1_t v195 = __riscv_vmv_v_x_i32m1(195, vl);
        __riscv_vse32_v_i32m1((int32_t *)&years[i], v195, vl);
        i += (int)vl;
    }

    const ptrdiff_t stride3_bytes = (ptrdiff_t)3 * (ptrdiff_t)sizeof(int32_t);
    int remaining = (1000 + 2) / 3;
    int32_t *p = (int32_t *)&years[0];
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v200 = __riscv_vmv_v_x_i32m1(200, vl);
        __riscv_vsse32_v_i32m1(p, stride3_bytes, v200, vl);
        p += (ptrdiff_t)vl * 3;
        remaining -= (int)vl;
    }

    int j = 0;
    int32_t *row0 = (int32_t *)&days[0][1];
    int32_t *row1 = (int32_t *)&days[1][1];
    while (j < 10) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - j));
        vint32m1_t v20 = __riscv_vmv_v_x_i32m1(20, vl);
        __riscv_vse32_v_i32m1(row0 + j, v20, vl);
        __riscv_vse32_v_i32m1(row1 + j, v20, vl);
        j += (int)vl;
    }
}
