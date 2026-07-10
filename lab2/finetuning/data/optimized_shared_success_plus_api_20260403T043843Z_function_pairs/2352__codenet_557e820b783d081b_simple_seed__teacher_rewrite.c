/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2352
 * Dataset record id: teacher::codenet_557e820b783d081b_simple_seed::grounded_direct_v1
 * sample_id: codenet_557e820b783d081b_simple_seed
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
void clear_ban_window(int h, int (*restrict ban)[5]) {
    int *restrict p = &ban[h][0];
    for (int i = 0; i < 55; ++i) {
        p[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_ban_window(int h, int (*restrict ban)[5])
{
    int *restrict p = &ban[h][0];
    int32_t *base = (int32_t *)p;
    size_t n = (size_t)55;

    while (n) {
        size_t vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t z = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(base, z, vl);
        base += vl;
        n -= vl;
    }
}
