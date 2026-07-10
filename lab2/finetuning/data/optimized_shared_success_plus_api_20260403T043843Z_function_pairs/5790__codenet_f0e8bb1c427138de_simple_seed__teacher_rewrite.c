/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5790
 * Dataset record id: teacher::codenet_f0e8bb1c427138de_simple_seed::grounded_direct_v1
 * sample_id: codenet_f0e8bb1c427138de_simple_seed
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
int total_step(const int *locations, int N) {
    int total_step = 0;
    for (int i = 1; i < N + 1; i++) {
        int diff = locations[i] - locations[i - 1];
        total_step += (diff >= 0) ? diff : -diff;
    }
    return total_step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int total_step(const int *locations, int N)
{
    if (N <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i <= N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i + 1));
        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(locations + i), vl);
        vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(locations + i - 1), vl);
        vint32m1_t vdiff = __riscv_vadd_vv_i32m1(vcur, __riscv_vmul_vx_i32m1(vprev, (int32_t)-1, vl), vl);
        vint32m1_t vneg = __riscv_vmul_vx_i32m1(vdiff, (int32_t)-1, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
