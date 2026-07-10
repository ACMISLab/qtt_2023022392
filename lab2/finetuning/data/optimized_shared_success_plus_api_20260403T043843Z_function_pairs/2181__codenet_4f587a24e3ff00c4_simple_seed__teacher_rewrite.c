/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2181
 * Dataset record id: teacher::codenet_4f587a24e3ff00c4_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f587a24e3ff00c4_simple_seed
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
int find_nth_prime_stride(const int *A, int len, int D, int N)
{
    if (A == 0 || len <= 0 || D <= 0 || N <= 0) return -1;

    int cnt = 0;
    for (int idx = 0; idx < len; idx += D)
    {
        int x = A[idx];
        if (x < 2) continue;

        int is_prime = 1;
        for (int j = 2; j <= x / j; ++j)
        {
            if (x % j == 0)
            {
                is_prime = 0;
                break;
            }
        }

        if (is_prime && ++cnt == N) return x;
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_nth_prime_stride(const int *A, int len, int D, int N)
{
    if (A == 0 || len <= 0 || D <= 0 || N <= 0) return -1;

    int cnt = 0;

    for (int idx = 0; idx < len; idx += D) {
        int x = A[idx];
        if (x < 2) continue;

        int is_prime = 1;
        int limit;
        {
            int hi = 46340;
            if (hi > x) hi = x;
            int lo = 1;
            int ans = 1;
            while (lo <= hi) {
                int mid = lo + ((hi - lo) >> 1);
                if (mid <= x / mid) {
                    ans = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            limit = ans;
        }

        for (int j = 2; j <= limit; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j + 1));
            vuint32m1_t vj = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)j, vl);
            vuint32m1_t vx = __riscv_vmv_v_x_u32m1((uint32_t)x, vl);
            vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vx, vj, vl);
            vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
            if (__riscv_vcpop_m_b32(m, vl) != 0) {
                is_prime = 0;
                break;
            }
            j += (int)vl;
        }

        if (is_prime && ++cnt == N) return x;
    }

    return -1;
}
