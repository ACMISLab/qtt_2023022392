/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3030
 * Dataset record id: teacher::codenet_705e2d7237cfdd85_simple_seed::grounded_direct_v1
 * sample_id: codenet_705e2d7237cfdd85_simple_seed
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
void update_ans_simple(int *ans_arr, const int *y_arr, const int *sumy_arr, int n, int m) {
    int extra = 10 - m;
    if (extra < 0) extra = 0;
    for (int i = 0; i < n; ++i) {
        int y = y_arr[i];
        int ans = ans_arr[i];
        ans += (999 - y) * 10 * 20;
        ans -= sumy_arr[i] * 5;
        int is_mul3 = (y % 3 == 0);
        ans += is_mul3 * (extra * 20) + (1 - is_mul3) * y;
        ans_arr[i] = ans;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_ans_simple(int *ans_arr, const int *y_arr, const int *sumy_arr, int n, int m)
{
    int extra = 10 - m;
    if (extra < 0) extra = 0;
    int32_t extra20 = (int32_t)(extra * 20);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *py = (const int32_t *)(y_arr + i);
        const int32_t *psum = (const int32_t *)(sumy_arr + i);
        int32_t *pans = (int32_t *)(ans_arr + i);

        vint32m1_t vy = __riscv_vle32_v_i32m1(py, vl);
        vint32m1_t vans = __riscv_vle32_v_i32m1(pans, vl);

        vint32m1_t vnegy = __riscv_vmul_vx_i32m1(vy, (int32_t)-1, vl);
        vint32m1_t vdiff = __riscv_vadd_vx_i32m1(vnegy, (int32_t)999, vl);
        vint32m1_t vdiff200 = __riscv_vmul_vx_i32m1(vdiff, (int32_t)200, vl);
        vans = __riscv_vadd_vv_i32m1(vans, vdiff200, vl);

        vint32m1_t vsumy = __riscv_vle32_v_i32m1(psum, vl);
        vint32m1_t vsumy_neg5 = __riscv_vmul_vx_i32m1(vsumy, (int32_t)-5, vl);
        vans = __riscv_vadd_vv_i32m1(vans, vsumy_neg5, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t is_mul3 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);
        vbool32_t not_mul3 = __riscv_vmsne_vx_i32m1_b32(vrem3, 0, vl);

        vans = __riscv_vadd_vx_i32m1_m(is_mul3, vans, extra20, vl);
        vans = __riscv_vadd_vv_i32m1_m(not_mul3, vans, vy, vl);

        __riscv_vse32_v_i32m1(pans, vans, vl);

        i += (int)vl;
    }
}
