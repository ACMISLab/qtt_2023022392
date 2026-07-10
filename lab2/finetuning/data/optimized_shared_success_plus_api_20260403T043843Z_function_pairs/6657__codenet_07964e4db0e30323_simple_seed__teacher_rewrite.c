/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6657
 * Dataset record id: teacher::codenet_07964e4db0e30323_simple_seed::grounded_direct_v1
 * sample_id: codenet_07964e4db0e30323_simple_seed
 * split: val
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
int simple_seed(const int *restrict m, int n, int ASCll) {
    int result = 0;
    int scale = 1;

    for (int i = 1; i < n; ++i) {
        scale *= 10;
    }

    for (int i = 0; i < n; ++i) {
        result += (m[i] - ASCll) * scale;
        scale /= 10;
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict m, int n, int ASCll)
{
    if (n <= 0) return 0;

    static const int32_t pow10[10] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000
    };

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vx = __riscv_vsub_vx_i32m1(vx, (int32_t)ASCll, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        uint32_t base = (uint32_t)(n - 1 - i);
        vuint32m1_t vbase = __riscv_vmv_v_x_u32m1(base, vl);
        vuint32m1_t idxu = __riscv_vsub_vv_u32m1(vbase, vid, vl);
        idxu = __riscv_vsll_vx_u32m1(idxu, 2, vl);
        vint32m1_t w = __riscv_vluxei32_v_i32m1(pow10, idxu, vl);

        vx = __riscv_vmul_vv_i32m1(vx, w, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vx, vl);

        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
