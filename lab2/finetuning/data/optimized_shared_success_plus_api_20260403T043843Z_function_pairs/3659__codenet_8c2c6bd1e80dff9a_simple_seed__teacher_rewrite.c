/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3659
 * Dataset record id: teacher::codenet_8c2c6bd1e80dff9a_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c2c6bd1e80dff9a_simple_seed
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
int isPrime(const int *n_ptr){
    int n = n_ptr[0];
    int i;
    if (n <= 1) return 0;
    for (i = 2; i * i <= n; ++i) {
        if (n % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(const int *n_ptr)
{
    int n = n_ptr[0];
    if (n <= 1) return 0;
    if (n <= 3) return 1;
    if ((n & 1) == 0) return 0;

    int limit = 1;
    {
        int lo = 1;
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

    if (limit < 3) return 1;

    int d = 3;
    while (d <= limit) {
        size_t remaining = (size_t)(((limit - d) / 2) + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vdiv =
            __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vidx, 2, vl), (uint32_t)d, vl);
        vuint32m1_t vn = __riscv_vmv_v_x_u32m1((uint32_t)n, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vn, vdiv, vl);
        vbool32_t mdiv = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        if (__riscv_vfirst_m_b32(mdiv, vl) >= 0) return 0;

        d += (int)(2 * (int)vl);
    }

    return 1;
}
