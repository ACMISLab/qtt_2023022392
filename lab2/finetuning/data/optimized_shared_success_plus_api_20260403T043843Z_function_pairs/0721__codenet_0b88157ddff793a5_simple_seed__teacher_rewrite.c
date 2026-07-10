/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0721
 * Dataset record id: teacher::codenet_0b88157ddff793a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b88157ddff793a5_simple_seed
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
void solve(int y, int x, int width, int *restrict ar, const int *restrict dy, const int *restrict dx) {
    ar[y * width + x] = 0;
    for (int i = 0; i < 8; ++i) {
        int idx = (y + dy[i]) * width + (x + dx[i]);
        int v = ar[idx];
        ar[idx] = v ? 0 : v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int y, int x, int width, int *restrict ar, const int *restrict dy, const int *restrict dx)
{
    int base = y * width + x;

    ar[base] = 0;

    for (int i = 0; i < 8; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(8 - i));
        vint32m1_t vdy = __riscv_vle32_v_i32m1((const int32_t *)(dy + i), vl);
        vint32m1_t vdx = __riscv_vle32_v_i32m1((const int32_t *)(dx + i), vl);
        vint32m1_t vidx = __riscv_vmul_vx_i32m1(vdy, (int32_t)width, vl);
        vidx = __riscv_vadd_vv_i32m1(vidx, vdx, vl);
        vidx = __riscv_vadd_vx_i32m1(vidx, base, vl);

        vuint32m1_t vbyte = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        vbyte = __riscv_vsll_vx_u32m1(vbyte, 2, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsoxei32_v_i32m1((int32_t *)ar, vbyte, vzero, vl);
        i += (int)vl;
    }
}
