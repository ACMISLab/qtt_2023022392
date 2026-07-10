/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3703
 * Dataset record id: teacher::codenet_8e10d0a9b329bd3e_simple_seed::grounded_direct_v1
 * sample_id: codenet_8e10d0a9b329bd3e_simple_seed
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
int simple_seed(const int *restrict dic, int a) {
    int ans = 0;
    int kake = 1;

    for (int i = 1; i < a; ++i) {
        kake *= 10;
    }

    for (int i = 0; i < a; ++i) {
        ans += dic[i] * kake;
        kake /= 10;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict dic, int a)
{
    if (a <= 0) {
        return 0;
    }

    int32_t kake = 1;

    for (int i = 1; i < a; ++i) {
        kake *= 10;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)a);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t pow10_arr[vlmax];
    pow10_arr[0] = 1;
    for (size_t i = 1; i < vlmax; ++i) {
        pow10_arr[i] = (int32_t)(pow10_arr[i - 1] * 10);
    }
    const vint32m1_t vp10 = __riscv_vle32_v_i32m1((const int32_t *)pow10_arr, vlmax);

    vint32m1_t vacc = vzero;

    for (int i = 0; i < a; i += (int)vlmax) {
        size_t remaining = (size_t)(a - i);
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t vdig = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(dic + i), vlmax);

        vint32m1_t vkake = __riscv_vmv_v_x_i32m1(kake, vlmax);
        vint32m1_t vweight = __riscv_vdiv_vv_i32m1(vkake, vp10, vlmax);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vweight, vlmax);
        vprod = __riscv_vmerge_vvm_i32m1(vzero, vprod, active, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vlmax);

        int step = (remaining < vlmax) ? (int)remaining : (int)vlmax;
        for (int s = 0; s < step; ++s) {
            kake /= 10;
        }
    }

    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
}
