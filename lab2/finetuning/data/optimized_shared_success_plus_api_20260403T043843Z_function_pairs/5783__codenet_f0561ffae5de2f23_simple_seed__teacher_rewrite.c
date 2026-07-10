/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5783
 * Dataset record id: teacher::codenet_f0561ffae5de2f23_simple_seed::grounded_direct_v1
 * sample_id: codenet_f0561ffae5de2f23_simple_seed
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
void makearray(int *array, int len, int n) {
    for (int i = 0; i < len; ++i) {
        array[i] = n;
        if (n > 0) {
            --n;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void makearray(int *array, int len, int n)
{
    if (len <= 0) {
        return;
    }

    int i = 0;

    if (n <= 0) {
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)n, vl);
            __riscv_vse32_v_i32m1((int32_t *)array + i, v, vl);
            i += (int)vl;
        }
        return;
    }

    int ncur = n;
    while (i < len && ncur > 0) {
        int remaining = len - i;
        int chunk = remaining;
        if (chunk > ncur) chunk = ncur;

        size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vneg = __riscv_vmul_vx_u32m1(vidx, 0xffffffffu, vl);
        vuint32m1_t vout = __riscv_vadd_vx_u32m1(vneg, (uint32_t)ncur, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(array + i), vout, vl);

        i += (int)vl;
        ncur -= (int)vl;
    }

    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)array + i, v0, vl);
        i += (int)vl;
    }
}
