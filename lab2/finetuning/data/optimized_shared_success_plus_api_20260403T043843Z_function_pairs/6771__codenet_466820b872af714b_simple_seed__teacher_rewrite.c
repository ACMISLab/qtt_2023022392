/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6771
 * Dataset record id: teacher::codenet_466820b872af714b_simple_seed::grounded_direct_v1
 * sample_id: codenet_466820b872af714b_simple_seed
 * split: val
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
int digits_to_int(const int *arr, int length, int cnt) {
    if (cnt >= length) cnt = length;
    int ten = 1;
    for (int i = 1; i < cnt; i++) ten *= 10;
    int ans = 0;
    for (int i = 0; i < cnt; i++) {
        ans += arr[i] * ten;
        ten /= 10;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digits_to_int(const int *arr, int length, int cnt)
{
    if (cnt >= length) {
        cnt = length;
    }

    int ten = 1;
    for (int i = 1; i < cnt; i++) {
        ten *= 10;
    }

    if (cnt <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int ten_cur = ten;
    for (int i = 0; i < cnt;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - i));
        int32_t pow_buf[vl];

        int t = ten_cur;
        for (size_t lane = 0; lane < vl; ++lane) {
            pow_buf[lane] = (int32_t)t;
            t /= 10;
        }
        ten_cur = t;

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)pow_buf, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vd, vp, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int ans = __riscv_vmv_x_s_i32m1_i32(vsum);
    return ans;
}
