/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4425
 * Dataset record id: teacher::codenet_ab60a49203093bd8_simple_seed::grounded_direct_v1
 * sample_id: codenet_ab60a49203093bd8_simple_seed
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
int solve(int n, const int a[6]){
    int ans = 0;
    int i = 0;
    while(n > 0){
        if(n >= a[i]){
            n -= a[i];
            ans++;
            i = 0;
        }else{
            i++;
            if(i == 6){
                return -1;
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, const int a[6])
{
    int ans = 0;
    size_t vl = __riscv_vsetvl_e32m1(6);
    vint32m1_t v_a = __riscv_vle32_v_i32m1((const int32_t *)a, vl);
    while (n > 0) {
        vbool32_t m_fit = __riscv_vmsle_vx_i32m1_b32(v_a, n, vl);
        long idx = __riscv_vfirst_m_b32(m_fit, vl);
        if (idx < 0) {
            return -1;
        }

        n -= a[idx];
        ans++;
    }

    return ans;
}
