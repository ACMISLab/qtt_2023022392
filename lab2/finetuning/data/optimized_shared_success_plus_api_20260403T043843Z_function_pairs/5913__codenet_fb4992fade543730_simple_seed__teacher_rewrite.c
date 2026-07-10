/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5913
 * Dataset record id: teacher::codenet_fb4992fade543730_simple_seed::grounded_direct_v1
 * sample_id: codenet_fb4992fade543730_simple_seed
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
int is_prime(int n, int *mods) {
    int is_prime_flag = 1;
    if (n <= 1) is_prime_flag = 0;
    for (int i = 2; i * i <= n; ++i) {
        mods[i - 2] = n % i;
        if (mods[i - 2] == 0) is_prime_flag = 0;
    }
    return is_prime_flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime(int n, int *mods)
{
    int is_prime_flag = 1;
    if (n <= 1) is_prime_flag = 0;

    int limit = 1;
    if (n >= 4) {
        int lo = 0;
        int hi = 46340;
        while (lo <= hi) {
            int mid = lo + ((hi - lo) >> 1);
            int64_t sq = (int64_t)mid * (int64_t)mid;
            if (sq <= (int64_t)n) {
                limit = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }

    for (int i = 2; i <= limit; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i + 1));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vden = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vn = __riscv_vmv_v_x_u32m1((uint32_t)n, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vn, vden, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(mods + (i - 2)), vrem, vl);

        vbool32_t m_zero = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
        if (__riscv_vfirst_m_b32(m_zero, vl) >= 0) is_prime_flag = 0;

        i += (int)vl;
    }

    return is_prime_flag;
}
