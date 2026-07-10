/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1714
 * Dataset record id: teacher::codenet_3d15726c08d4271d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d15726c08d4271d_simple_seed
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
void solve(int *restrict data, int max, int a0) {
    if (max <= 0) return;
    for (int i = 0; i < max; ++i) data[i] = -1;
    int i = 0;
    int a = a0 % max;
    a = (a < 0) ? (a + max) : a;
    while (data[a] == -1) {
        data[a] = i;
        ++i;
        int next_a = a + 1;
        a = (next_a == max) ? 0 : next_a;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int *restrict data, int max, int a0)
{
    if (max <= 0) return;

    int a = a0 % max;
    if (a < 0) a += max;

    int idx = a;
    uint32_t base = 0;
    while (idx < max) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - idx));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vu = __riscv_vadd_vx_u32m1(vid, base, vl);
        vint32m1_t v = __riscv_vreinterpret_v_u32m1_i32m1(vu);
        __riscv_vse32_v_i32m1((int32_t *)data + idx, v, vl);
        idx += (int)vl;
        base += (uint32_t)vl;
    }

    idx = 0;
    base = (uint32_t)(max - a);
    while (idx < a) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(a - idx));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vu = __riscv_vadd_vx_u32m1(vid, base, vl);
        vint32m1_t v = __riscv_vreinterpret_v_u32m1_i32m1(vu);
        __riscv_vse32_v_i32m1((int32_t *)data + idx, v, vl);
        idx += (int)vl;
        base += (uint32_t)vl;
    }
}
