/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3297
 * Dataset record id: teacher::codenet_7d4849f33ac5c0d1_simple_seed::grounded_direct_v1
 * sample_id: codenet_7d4849f33ac5c0d1_simple_seed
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
int step_north_clear(int (*restrict mas)[21], int curx, int cury, int w, char d, int *restrict n) {
    if (d != 'N' || w <= 0 || cury >= 20) {
        return cury;
    }

    int steps = w;
    int max_steps = 20 - cury;
    if (steps > max_steps) {
        steps = max_steps;
    }

    int i = 0;
    int *restrict row = mas[curx];
    while (i < steps) {
        int y = cury + 1 + i;
        int v = row[y];
        int hit = (v == 1);
        row[y] = hit ? 0 : v;
        *n -= hit;
        ++i;
    }

    return cury + steps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int step_north_clear(int (*restrict mas)[21], int curx, int cury, int w, char d, int *restrict n) {
    if (d != 'N' || w <= 0 || cury >= 20) {
        return cury;
    }

    int steps = w;
    int max_steps = 20 - cury;
    if (steps > max_steps) {
        steps = max_steps;
    }

    int *restrict row = mas[curx];
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
    vuint32m1_t hit_acc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int offset = cury + 1;
    int remaining = steps;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + offset), vl);
        vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

        v = __riscv_vmerge_vxm_i32m1(v, 0, m_hit, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row + offset), v, vl);

        const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
        const vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_hit, vl);
        hit_acc = __riscv_vadd_vv_u32m1_tu(hit_acc, hit_acc, inc, vl);

        offset += (int)vl;
        remaining -= (int)vl;
    }

    const vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(hit_acc, __riscv_vmv_v_x_u32m1(0u, vlmax), vlmax);
    uint32_t hit_total = 0;
    __riscv_vse32_v_u32m1(&hit_total, red, 1);
    *n -= (int)hit_total;

    return cury + steps;
}
