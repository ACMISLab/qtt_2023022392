/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1578
 * Dataset record id: teacher::codenet_38375d8801ef20d4_simple_seed::grounded_direct_v1
 * sample_id: codenet_38375d8801ef20d4_simple_seed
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
long long solve(int *a, int n) {
    long long ans = 0;
    int add = 1;
    while (add > 0) {
        add = 0;
        for (int i = 0; i < n; ++i) {
            int v = *(a + i);
            int dec = v > 0;
            *(a + i) = v - dec;
            add += dec;
        }
        ans += add;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long solve(int *a, int n)
{
    if (n <= 0) {
        return 0;
    }

    int32_t *p = (int32_t *)a;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero32, v, mpos, vl);
        vint64m2_t vpos_w = __riscv_vwadd_vx_i64m2(vpos, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vpos_w, vl);

        vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(v, 0, mpos, vl);
        __riscv_vse32_v_i32m1(p + i, vnew, vl);

        i += (int)vl;
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, (size_t)1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
    int64_t ans = 0;
    __riscv_vse64_v_i64m1(&ans, red, (size_t)1);
    return (long long)ans;
}
