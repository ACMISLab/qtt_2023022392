/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6038
 * Dataset record id: teacher::codenet_3b225436ce46a90e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3b225436ce46a90e_simple_seed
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
void revise(int h, int a[restrict static h][5], const int flag[restrict static h][5]) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < 5; ++j) {
            a[i][j] = flag[i][j] ? -1 : a[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void revise(int h, int a[restrict static h][5], const int flag[restrict static h][5])
{
    const size_t vl = __riscv_vsetvl_e32m2(5);
    const vint32m2_t vfill = __riscv_vmv_v_x_i32m2(-1, vl);

    for (int i = 0; i < h; ++i) {
        const vint32m2_t vflag = __riscv_vle32_v_i32m2((const int32_t *)&flag[i][0], vl);
        const vbool16_t m = __riscv_vmsne_vx_i32m2_b16(vflag, 0, vl);
        __riscv_vse32_v_i32m2_m(m, (int32_t *)&a[i][0], vfill, vl);
    }
}
