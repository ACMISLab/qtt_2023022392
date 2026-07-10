/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1480
 * Dataset record id: teacher::codenet_353d87326769f616_simple_seed::grounded_direct_v1
 * sample_id: codenet_353d87326769f616_simple_seed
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
int count_ones(const int *pl, int m) {
    int ans = 0;
    for (int i = 0; i <= m; ++i) {
        ans += (pl[i] == 1);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_ones(const int *pl, int m)
{
    if (m < 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)pl;
    size_t n = (size_t)(unsigned)m + 1u;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t vx = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vx, 1, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vincr, vl);

        i += vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t ans = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&ans, vred, vl1);
    return (int)ans;
}
