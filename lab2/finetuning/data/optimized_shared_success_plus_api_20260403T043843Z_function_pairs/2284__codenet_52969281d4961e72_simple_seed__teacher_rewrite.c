/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2284
 * Dataset record id: teacher::codenet_52969281d4961e72_simple_seed::grounded_direct_v1
 * sample_id: codenet_52969281d4961e72_simple_seed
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
int collect_odd_tetra(const int *restrict tetra, int n, int *restrict table, int *restrict odd_tetra) {
    int odd_count = 0;
    for (int i = 0; i < n; ++i) {
        int v = tetra[i];
        if (v % 2 != 0) {
            odd_tetra[odd_count] = v;
            ++odd_count;
            table[v] = 1;
        }
    }
    table[0] = 0;
    return odd_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_odd_tetra(const int *restrict tetra, int n, int *restrict table, int *restrict odd_tetra)
{
    int odd_count = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tetra + i), vl);
        const vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v);
        const vuint32m1_t vodd = __riscv_vand_vx_u32m1(vu, 1u, vl);
        const vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vodd, 0u, vl);

        const vuint32m1_t voff = __riscv_vsll_vx_u32m1(vu, 2, vl);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vsuxei32_v_i32m1_m(m_odd, (int32_t *)table, voff, vone, vl);

        const size_t cnt = __riscv_vcpop_m_b32(m_odd, vl);
        if (cnt != 0) {
            const vint32m1_t vpack = __riscv_vcompress_vm_i32m1(v, m_odd, vl);
            const size_t vl_out = __riscv_vsetvl_e32m1(cnt);
            __riscv_vse32_v_i32m1((int32_t *)(odd_tetra + odd_count), vpack, vl_out);
            odd_count += (int)cnt;
        }

        i += (int)vl;
    }

    table[0] = 0;
    return odd_count;
}
