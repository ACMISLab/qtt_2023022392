/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3661
 * Dataset record id: teacher::codenet_8c37a2c63888ad4c_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c37a2c63888ad4c_simple_seed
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
int is_prime_scalar(const int *p_ptr) {
    int p = *(p_ptr + 0);
    int is_prime = p >= 2;
    for (int i = 2; i <= p / i; ++i) {
        if (p % i == 0) {
            is_prime = 0;
        }
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_scalar(const int *p_ptr)
{
    int p = p_ptr[0];
    if (p < 2) return 0;
    if (p == 2) return 1;
    if ((p & 1) == 0) return 0;

    int limit = 1;
    {
        int lo = 1;
        int hi = 46340;
        while (lo <= hi) {
            int mid = lo + ((hi - lo) >> 1);
            int64_t sq = (int64_t)mid * (int64_t)mid;
            if (sq <= (int64_t)p) {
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
        vuint32m1_t vp = __riscv_vmv_v_x_u32m1((uint32_t)p, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vp, vdiv, vl);
        vbool32_t mdiv = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        if (__riscv_vfirst_m_b32(mdiv, vl) >= 0) return 0;

        d += (int)(2 * (int)vl);
    }

    return 1;
}
