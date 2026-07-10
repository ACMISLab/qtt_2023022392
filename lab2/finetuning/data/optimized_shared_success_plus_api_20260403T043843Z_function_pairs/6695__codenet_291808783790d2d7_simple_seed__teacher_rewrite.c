/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6695
 * Dataset record id: teacher::codenet_291808783790d2d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_291808783790d2d7_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int clear_nonzero_cells(int *map, int n) {
    int cleared = 0;
    for (int i = 0; i < n; ++i) {
        int v = map[i];
        cleared += (v != 0);
        map[i] = 0;
    }
    return cleared;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_nonzero_cells(int *map, int n)
{
    size_t i = 0;
    size_t nsz = (n <= 0) ? 0u : (size_t)n;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);
    vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i + vlmax <= nsz; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(map + i), vlmax);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
        vacc = __riscv_vadd_vx_u32m1_m(m, vacc, 1u, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(map + i), vzero_i32, vlmax);
    }

    if (i < nsz) {
        size_t vl = __riscv_vsetvl_e32m1(nsz - i);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(map + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_u32m1_m(m, vacc, 1u, vl);
        __riscv_vse32_v_i32m1((int32_t *)(map + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
    }

    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero_u32, vlmax);
    uint32_t cleared = __riscv_vmv_x_s_u32m1_u32(vsum);
    return (int)cleared;
}
