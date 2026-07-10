/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4588
 * Dataset record id: teacher::codenet_b18e753602c129e4_simple_seed::grounded_direct_v1
 * sample_id: codenet_b18e753602c129e4_simple_seed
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
void find_last_one(int W, int H, const char field[W][H], int *gx, int *gy) {
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            if (field[i][j] == '1') {
                *gx = i;
                *gy = j;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_last_one(int W, int H, const char field[W][H], int *gx, int *gy)
{
    if (W <= 0 || H <= 0) {
        return;
    }

    const size_t n = (size_t)W * (size_t)H;
    const uint8_t *p = (const uint8_t *)(const void *)field;
    const uint8_t target = (uint8_t)(unsigned char)'1';

    size_t i = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1(n);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
    const vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vlmax);

    vuint32m1_t vmax_idx = vzero;
    vuint32m1_t vfound = vzero;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e8mf4(n - i);

        vuint8mf4_t vb = __riscv_vle8_v_u8mf4(p + i, vl);
        vbool32_t m = __riscv_vmseq_vx_u8mf4_b32(vb, target, vl);

        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t cand = __riscv_vmerge_vvm_u32m1(vzero, idx, m, vl);
        vmax_idx = __riscv_vmaxu_vv_u32m1(vmax_idx, cand, vl);

        vuint32m1_t found_chunk = __riscv_vmerge_vvm_u32m1(vzero, vone, m, vl);
        vfound = __riscv_vmaxu_vv_u32m1(vfound, found_chunk, vl);

        i += vl;
    }

    vuint32m1_t found_red = __riscv_vredmaxu_vs_u32m1_u32m1(vfound, vzero, vlmax);
    uint32_t found = __riscv_vmv_x_s_u32m1_u32(found_red);
    if (!found) {
        return;
    }

    vuint32m1_t idx_red = __riscv_vredmaxu_vs_u32m1_u32m1(vmax_idx, vzero, vlmax);
    uint32_t max_idx = __riscv_vmv_x_s_u32m1_u32(idx_red);

    *gx = (int)(max_idx / (uint32_t)H);
    *gy = (int)(max_idx % (uint32_t)H);
}
