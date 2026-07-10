/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4051
 * Dataset record id: teacher::codenet_9c0e961e06c306ec_simple_seed::grounded_direct_v1
 * sample_id: codenet_9c0e961e06c306ec_simple_seed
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
int mark_prime_seed_simple(int *is_Prime, int max) {
    int count = 0;
    if (max > 0) {
        is_Prime[0] = 0;
    }
    if (max > 1) {
        is_Prime[1] = 0;
    }
    for (int i = 2; i < max; i++) {
        is_Prime[i] = 1;
    }
    for (int i = 4; i < max; i += 2) {
        is_Prime[i] = 0;
    }
    for (int i = 3; i * i < max; i += 2) {
        count += is_Prime[i];
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_seed_simple(int *is_Prime, int max)
{
    if (max > 0) {
        is_Prime[0] = 0;
    }
    if (max > 1) {
        is_Prime[1] = 0;
    }

    for (int i = 2; i < max;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
        __riscv_vse32_v_i32m1(is_Prime + i, __riscv_vmv_v_x_i32m1(1, vl), vl);
        i += (int)vl;
    }

    if (max > 4) {
        const long bstride = (long)2 * (long)sizeof(int);
        for (int i = 4; i < max;) {
            int rem = (max - i + 1) / 2;
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            __riscv_vsse32_v_i32m1(is_Prime + i, bstride, __riscv_vmv_v_x_i32m1(0, vl), vl);
            i += (int)(vl * 2);
        }
    }

    long long m = (long long)max - 1;
    int limit = 0;
    if (m >= 0) {
        long long lo = 0;
        long long hi = 46341;
        while (lo + 1 < hi) {
            long long mid = (lo + hi) >> 1;
            if (mid * mid <= m) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        limit = (int)lo;
    }

    if ((limit & 1) == 0) {
        --limit;
    }
    int count_elems = (limit >= 3) ? ((limit - 1) / 2) : 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const long odd_stride = (long)2 * (long)sizeof(int);
    vint32m1_t vsum = vzero;

    for (int j = 0; j < count_elems; j += (int)vlmax) {
        const unsigned rem = (unsigned)(count_elems - j);
        vbool32_t m_j = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_j, is_Prime + (3 + 2 * j), odd_stride, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(m_j, vsum, v, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
