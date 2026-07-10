/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2815
 * Dataset record id: teacher::codenet_678ffb957d705c60_simple_seed::grounded_direct_v1
 * sample_id: codenet_678ffb957d705c60_simple_seed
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
int normalize_num_binary_from_two(int *num, int n) {
    int active = 0;
    for (int i = 2; i < n; ++i) {
        int x = num[i];
        int y = x > 0;
        num[i] = y;
        active += y;
    }
    return active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_num_binary_from_two(int *num, int n)
{
    if (n <= 2) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - 2));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 2;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(num + i), vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vy = __riscv_vmerge_vxm_i32m1(vzero, 1, mpos, vl);

        __riscv_vse32_v_i32m1((int32_t *)(num + i), vy, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vy, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
