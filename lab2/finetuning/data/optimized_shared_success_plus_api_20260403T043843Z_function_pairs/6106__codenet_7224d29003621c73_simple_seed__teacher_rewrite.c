/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6106
 * Dataset record id: teacher::codenet_7224d29003621c73_simple_seed::whitelist_strict_v1
 * sample_id: codenet_7224d29003621c73_simple_seed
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
int aris(int n, int *res) {
    int count = 0;
    for (int i = 0; i <= n; ++i) {
        int keep = (i >= 2) && (res[i] != 0);
        res[i] = keep;
        count += keep;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int aris(int n, int *res)
{
    if (n < 0) {
        return 0;
    }

    res[0] = 0;
    if (n == 0) {
        return 0;
    }

    res[1] = 0;
    if (n == 1) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 2; i <= n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
        vint32m1_t v = __riscv_vle32_v_i32m1(res + i, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vkeep = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        __riscv_vse32_v_i32m1(res + i, vkeep, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vkeep, vl);
        i += (int)vl;
    }

    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(
        vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtot);
}
