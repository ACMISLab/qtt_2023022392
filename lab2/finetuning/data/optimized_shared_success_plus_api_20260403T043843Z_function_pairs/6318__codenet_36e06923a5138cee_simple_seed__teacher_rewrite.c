/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6318
 * Dataset record id: teacher::codenet_36e06923a5138cee_simple_seed::skeleton_first_v1
 * sample_id: codenet_36e06923a5138cee_simple_seed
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
int is_prime_seed(const int *values, int *flags, int idx) {
    int n = values[idx];
    int prime = n > 1;
    if (n > 2 && (n % 2) == 0) {
        prime = 0;
    }
    for (int i = 3; i * i <= n; i += 2) {
        prime = prime && ((n % i) != 0);
    }
    flags[idx] = prime;
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_seed(const int *values, int *flags, int idx)
{
    const int32_t n = (int32_t)values[idx];

    int prime = (n > 1);
    if (prime && n > 2 && ((n & 1) == 0)) {
        prime = 0;
    }

    if (prime && n >= 9) {
        int32_t limit;
        {
            int32_t lo = 0;
            int32_t hi = 46340;
            while (lo < hi) {
                int32_t mid = lo + ((hi - lo + 1) >> 1);
                int64_t sq = (int64_t)mid * (int64_t)mid;
                if (sq <= (int64_t)n) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            limit = lo;
        }

        int32_t i = 3;
        while (prime && i <= limit) {
            int32_t remaining = ((limit - i) >> 1) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vstep = __riscv_vsll_vx_u32m1(vid, 1, vl);
            vint32m1_t vdiv = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vstep),
                                                    i,
                                                    vl);
            vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);

            vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vdiv, vl);
            vbool32_t divisible = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            long first = __riscv_vfirst_m_b32(divisible, vl);
            if (first >= 0) {
                prime = 0;
                break;
            }

            i += (int32_t)(2 * (int32_t)vl);
        }
    }

    flags[idx] = prime;
    return prime;
}
