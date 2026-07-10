/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3918
 * Dataset record id: teacher::codenet_95cebaca1c06e88c_simple_seed::grounded_direct_v1
 * sample_id: codenet_95cebaca1c06e88c_simple_seed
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
int t(int *m, int w, int h, int sx, int sy) {
    for (int idx = 0; idx < w * h; ++idx) {
        m[idx] = -1;
    }
    m[sx * h + sy] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int t(int *m, int w, int h, int sx, int sy)
{
    int total = w * h;
    if (total > 0) {
        size_t i = 0;
        int32_t *base = (int32_t *)m;
        size_t total_u = (size_t)total;
        while (i < total_u) {
            size_t vl = __riscv_vsetvl_e32m4(total_u - i);
            vint32m4_t vneg1 = __riscv_vmv_v_x_i32m4(-1, vl);
            __riscv_vse32_v_i32m4(base + i, vneg1, vl);
            i += vl;
        }
    }
    m[sx * h + sy] = 0;
    return 0;
}
