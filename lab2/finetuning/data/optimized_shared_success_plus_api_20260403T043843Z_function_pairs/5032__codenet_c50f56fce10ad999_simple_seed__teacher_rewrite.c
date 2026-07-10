/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5032
 * Dataset record id: teacher::codenet_c50f56fce10ad999_simple_seed::grounded_direct_v1
 * sample_id: codenet_c50f56fce10ad999_simple_seed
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
void keta(const unsigned int *a, int *out, int n) {
    int i = 0;
    while (i < n) {
        unsigned int x = a[i];
        int res = 0;
        res += x > 0u;
        res += x >= 10u;
        res += x >= 100u;
        res += x >= 1000u;
        res += x >= 10000u;
        res += x >= 100000u;
        res += x >= 1000000u;
        res += x >= 10000000u;
        res += x >= 100000000u;
        res += x >= 1000000000u;
        out[i] = res;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void keta(const unsigned int *a, int *out, int n)
{
    int i = 0;
    const uint32_t *pa = (const uint32_t *)a;
    int32_t *po = (int32_t *)out;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vx = __riscv_vle32_v_u32m1(pa + i, vl);

        vint32m1_t vres = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m;

        m = __riscv_vmsne_vx_u32m1_b32(vx, 0u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 10u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 100u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 1000u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 10000u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 100000u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 1000000u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 10000000u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 100000000u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vx, 1000000000u, vl);
        vres = __riscv_vadd_vv_i32m1(vres, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

        __riscv_vse32_v_i32m1(po + i, vres, vl);
        i += (int)vl;
    }
}
