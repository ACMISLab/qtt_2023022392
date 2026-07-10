/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1635
 * Dataset record id: teacher::codenet_3a55464c111ea7d6_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a55464c111ea7d6_simple_seed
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
int reset_equal_prefix_and_accumulate(int *a, int n, int b, int c) {
    int j = 0;
    int ans = 0;
    int flag = 0;
    if (c >= 3) {
        ans += c * b;
        while (j < n && a[j] == b) {
            a[j] = 0;
            ++j;
            flag = 1;
        }
    }
    return ans + flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reset_equal_prefix_and_accumulate(int *a, int n, int b, int c)
{
    int ans = 0;
    int flag = 0;

    if (c >= 3) {
        ans = c * b;

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + j), vl);
            vbool32_t mneq = __riscv_vmsne_vx_i32m1_b32(va, b, vl);
            long first = __riscv_vfirst_m_b32(mneq, vl);

            if (first < 0) {
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + j), vz, vl);
                flag = 1;
                j += (int)vl;
                continue;
            }

            if (first > 0) {
                for (long k = 0; k < first; ++k) {
                    a[j + (int)k] = 0;
                }
                flag = 1;
            }
            break;
        }
    }

    return ans + flag;
}
