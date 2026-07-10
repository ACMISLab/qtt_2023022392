/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5340
 * Dataset record id: teacher::codenet_d424db66b067a3a2_simple_seed::grounded_direct_v1
 * sample_id: codenet_d424db66b067a3a2_simple_seed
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
void Set(int *mas, int h, int w, int *cnt){
    for(int i = 0; i < h * w; ++i){
        *(mas + i) = 0;
    }
    *cnt = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Set(int *mas, int h, int w, int *cnt)
{
    int n = h * w;
    *cnt = 0;
    if (n <= 0) {
        return;
    }

    size_t remaining = (size_t)n;
    int32_t *p = (int32_t *)mas;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(p, v0, vl);
        p += vl;
        remaining -= vl;
    }
}
