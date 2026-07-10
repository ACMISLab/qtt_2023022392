/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5902
 * Dataset record id: teacher::codenet_fa4f7e134f1ad76b_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa4f7e134f1ad76b_simple_seed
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
uint32_t has_single_stone_holder_and_total(const uint32_t *restrict players, uint32_t n, uint32_t num) {
    uint32_t has_stones = 0;
    uint32_t count = 0;

    for (uint32_t i = 0; i < n; ++i) {
        has_stones += (players[i] > 0u) ? 1u : 0u;
        count += players[i];
    }

    return (has_stones == 1u && count == num) ? 1u : 0u;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
uint32_t has_single_stone_holder_and_total(const uint32_t *restrict players, uint32_t n, uint32_t num)
{
    if (n == 0u)
        return 0u;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vhas = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (uint32_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t v = __riscv_vle32_v_u32m1(players + i, vl);
        vsum = __riscv_vadd_vv_u32m1(vsum, v, vl);

        vbool32_t nz = __riscv_vmsne_vx_u32m1_b32(v, 0u, vl);
        vhas = __riscv_vadd_vx_u32m1_m(nz, vhas, 1u, vl);

        i += (uint32_t)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
    uint32_t count = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(vsum, vzero, vlmax));
    uint32_t has_stones =
        __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(vhas, vzero, vlmax));

    return (has_stones == 1u && count == num) ? 1u : 0u;
}
