/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5633
 * Dataset record id: teacher::codenet_e3a6c655878d8109_simple_seed::grounded_direct_v1
 * sample_id: codenet_e3a6c655878d8109_simple_seed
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
    for (int i = 0; i < a; ++i) {
        int kake = 1;
        int cnt = a - i;
        while (cnt > 1) {
            --cnt;
            kake *= 10;
        }
        ans += dic[i] * kake;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict dic, int a)
{
    if (a <= 0) return 0;

    int32_t kake[/*VLA*/ (size_t)a];
    kake[a - 1] = 1;
    for (int i = a - 2; i >= 0; --i) {
        kake[i] = (int32_t)(kake[i + 1] * 10);
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)a);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);

    int i = 0;
    while (i < a) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(a - i));
        vint32m1_t vdic = __riscv_vle32_v_i32m1((const int32_t *)(dic + i), vl);
        vint32m1_t vkake = __riscv_vle32_v_i32m1((const int32_t *)(kake + i), vl);
        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vdic, vkake, vl);
        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vprod, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl_acc);
    return (int)__riscv_vmv_x_s_i64m1_i64(vred);
}
