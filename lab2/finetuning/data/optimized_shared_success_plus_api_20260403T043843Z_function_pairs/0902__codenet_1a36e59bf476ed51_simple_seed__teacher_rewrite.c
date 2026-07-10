/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0902
 * Dataset record id: teacher::codenet_1a36e59bf476ed51_simple_seed::grounded_direct_v1
 * sample_id: codenet_1a36e59bf476ed51_simple_seed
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
int simple_seed_retry(const int *arr, int d, int y, int m) {
    int ans = 0;
    int mode = (y % 3 == 0 || m % 2 == 1);
    for (int i = d; i < 21; ++i) {
        int v = *(arr + i);
        ans += mode ? 1 : (v & 1);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_retry(const int *arr, int d, int y, int m)
{
    int mode = (y % 3 == 0 || m % 2 == 1);

    if (d >= 21) return 0;
    if (mode) return 21 - d;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = d; i < 21; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(21 - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vp = __riscv_vand_vx_i32m1(va, 1, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vp, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
