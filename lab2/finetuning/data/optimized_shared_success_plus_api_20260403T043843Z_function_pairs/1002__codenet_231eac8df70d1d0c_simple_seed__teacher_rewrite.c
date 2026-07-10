/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1002
 * Dataset record id: teacher::codenet_231eac8df70d1d0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_231eac8df70d1d0c_simple_seed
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
int simple_seed_retry(int *arr, int m, int y) {
    int ans = 0;
    int extra = (y % 3 == 0) || (m % 2 == 1);
    for (int i = m + 1; i < 11; ++i) {
        int v = arr[i];
        v += 19 + ((i % 2) != 0);
        v += extra;
        arr[i] = v;
        ans += v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_retry(int *arr, int m, int y)
{
    int extra = ((y % 3) == 0) || ((m % 2) == 1);
    int start = m + 1;
    if (start >= 11) {
        return 0;
    }

    int n = 11 - start;
    int32_t add_base = (int32_t)(19 + extra);

    size_t len = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(len);
    size_t vec_len = len - (len % vl);
    size_t i = 0;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    for (; i < vec_len; i += vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + start + (int)i), vl);

        int32_t inc_buf[16];
        for (size_t k = 0; k < vl; ++k) {
            int idx = start + (int)i + (int)k;
            inc_buf[k] = add_base + (int32_t)((idx & 1) != 0);
        }
        vint32m1_t vinc = __riscv_vle32_v_i32m1((const int32_t *)inc_buf, vl);

        vint32m1_t vout = __riscv_vadd_vv_i32m1(v, vinc, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + start + (int)i), vout, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
    }

    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vacc0, vl);
    int32_t ans = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&ans, vred, vl1);

    for (; i < len; ++i) {
        int idx = start + (int)i;
        int v = arr[idx];
        v += 19 + ((idx % 2) != 0);
        v += extra;
        arr[idx] = v;
        ans += (int32_t)v;
    }

    return (int)ans;
}
