/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5951
 * Dataset record id: teacher::codenet_ff074126855db952_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff074126855db952_simple_seed
 * split: train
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
int count_valid_two_neighbors(const int *field, int a, int b, int x, int y) {
    int count = 0;
    for (int i = 0; i < 2; i++) {
        int nx = x + (i == 0);
        int ny = y + (i == 1);
        if (!(0 <= nx && nx < a && 0 <= ny && ny < b && field[ny * a + nx])) {
            continue;
        }
        count++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_valid_two_neighbors(const int *field, int a, int b, int x, int y)
{
    size_t vl = __riscv_vsetvl_e32m1((size_t)2);

    int32_t nx_arr[2] = {(int32_t)(x + 1), (int32_t)x};
    int32_t ny_arr[2] = {(int32_t)y, (int32_t)(y + 1)};
    vint32m1_t vnx = __riscv_vle32_v_i32m1(nx_arr, vl);
    vint32m1_t vny = __riscv_vle32_v_i32m1(ny_arr, vl);

    vbool32_t nx_lt0 = __riscv_vmslt_vx_i32m1_b32(vnx, 0, vl);
    vbool32_t ny_lt0 = __riscv_vmslt_vx_i32m1_b32(vny, 0, vl);
    vbool32_t nx_ge0 = __riscv_vmnot_m_b32(nx_lt0, vl);
    vbool32_t ny_ge0 = __riscv_vmnot_m_b32(ny_lt0, vl);

    vbool32_t nx_lt_a = __riscv_vmslt_vx_i32m1_b32(vnx, a, vl);
    vbool32_t ny_lt_b = __riscv_vmslt_vx_i32m1_b32(vny, b, vl);

    vbool32_t in_x = __riscv_vmand_mm_b32(nx_ge0, nx_lt_a, vl);
    vbool32_t in_y = __riscv_vmand_mm_b32(ny_ge0, ny_lt_b, vl);
    vbool32_t in_bounds = __riscv_vmand_mm_b32(in_x, in_y, vl);

    vint32m1_t vbase = __riscv_vmul_vx_i32m1(vny, a, vl);
    vint32m1_t vidx = __riscv_vadd_vv_i32m1(vbase, vnx, vl);
    vuint32m1_t uidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
    vuint32m1_t uoff = __riscv_vsll_vx_u32m1(uidx, 2, vl);

    vint32m1_t vval = __riscv_vluxei32_v_i32m1_m(in_bounds, (const int32_t *)field, uoff, vl);
    vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vval, 0, vl);
    vbool32_t valid = __riscv_vmand_mm_b32(in_bounds, nz, vl);

    return (int)__riscv_vcpop_m_b32(valid, vl);
}
