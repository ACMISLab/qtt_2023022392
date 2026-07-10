/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3790
 * Dataset record id: teacher::codenet_91a1ac3f7ad197a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_91a1ac3f7ad197a8_simple_seed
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
int collect_primes_simple(int n, int *is_prime, int *p) {
    int sum = 0;
    is_prime[0] = 0;
    is_prime[1] = 0;
    for (int i = 2; i <= 2 * n; ++i) {
        int flag = is_prime[i] != 0;
        p[sum] = i;
        sum += flag;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes_simple(int n, int *is_prime, int *p)
{
    int sum = 0;
    is_prime[0] = 0;
    is_prime[1] = 0;

    int end = 2 * n;
    for (int i = 2; i <= end;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i + 1));
        vint32m1_t vprim = __riscv_vle32_v_i32m1((const int32_t *)(is_prime + i), vl);
        vbool32_t mprim = __riscv_vmsne_vx_i32m1_b32(vprim, 0, vl);

        size_t cnt = __riscv_vcpop_m_b32(mprim, vl);
        if (cnt) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vvals = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vcomp = __riscv_vcompress_vm_u32m1(vvals, mprim, vl);

            size_t vl2 = __riscv_vsetvl_e32m1(cnt);
            __riscv_vse32_v_u32m1((uint32_t *)(p + sum), vcomp, vl2);
            sum += (int)cnt;
        }

        i += (int)vl;
    }

    if (end >= 2 && is_prime[end] == 0) {
        p[sum] = end;
    }

    return sum;
}
