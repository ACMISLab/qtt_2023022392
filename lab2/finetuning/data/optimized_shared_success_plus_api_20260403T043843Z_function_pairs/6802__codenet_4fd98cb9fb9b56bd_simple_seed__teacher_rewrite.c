/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6802
 * Dataset record id: teacher::codenet_4fd98cb9fb9b56bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_4fd98cb9fb9b56bd_simple_seed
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
void douteki(int *T, const int C[6], int max) {
    for (int j = 0; j <= max; ++j) T[j] = 10000;
    T[0] = 0;
    for (int i = 0; i < 6; ++i) {
        for (int j = C[i]; j <= max; ++j) {
            int v = T[j - C[i]] + 1;
            if (v < T[j]) T[j] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void douteki(int *T, const int C[6], int max)
{
    int32_t *t32 = (int32_t *)T;

    if (max >= 0) {
        int j = 0;
        while (j <= max) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max - j + 1));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(10000, vl);
            __riscv_vse32_v_i32m1(t32 + j, vfill, vl);
            j += (int)vl;
        }
    }

    T[0] = 0;

    for (int i = 0; i < 6; ++i) {
        int d = C[i];
        if (d <= 0) continue;

        for (int j = d; j <= max; ) {
            size_t avl = (size_t)(max - j + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            if (vl > (size_t)d) vl = (size_t)d;

            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(t32 + j), vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(t32 + (j - d)), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
            vint32m1_t vupd = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
            __riscv_vse32_v_i32m1((int32_t *)(t32 + j), vupd, vl);

            j += (int)vl;
        }
    }
}
