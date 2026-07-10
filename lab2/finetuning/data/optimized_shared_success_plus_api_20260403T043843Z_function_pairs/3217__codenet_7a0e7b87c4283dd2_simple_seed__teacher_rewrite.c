/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3217
 * Dataset record id: teacher::codenet_7a0e7b87c4283dd2_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a0e7b87c4283dd2_simple_seed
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
int accumulate_simple_scores(const int *years, int n, int *scores) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        int y = years[i];
        int v = (y % 3 == 0) ? 200 : 195;
        scores[i] = v;
        ans += v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_simple_scores(const int *years, int n, int *scores)
{
    if (n <= 0) return 0;

    size_t i = 0;
    size_t n_left = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(n_left);

    vint32m1_t v195 = __riscv_vmv_v_x_i32m1(195, vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (; i + vl <= n_left; i += vl) {
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(years + i), vl);
        vint32m1_t vmod = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
        vint32m1_t vscore = __riscv_vmerge_vxm_i32m1(v195, 200, m, vl);

        __riscv_vse32_v_i32m1((int32_t *)(scores + i), vscore, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vscore, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int ans = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < n_left; ++i) {
        int y = years[i];
        int v = (y % 3 == 0) ? 200 : 195;
        scores[i] = v;
        ans += v;
    }
    return ans;
}
