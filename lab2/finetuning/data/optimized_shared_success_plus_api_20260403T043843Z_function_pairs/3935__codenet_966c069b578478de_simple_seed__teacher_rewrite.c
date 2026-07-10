/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3935
 * Dataset record id: teacher::codenet_966c069b578478de_simple_seed::grounded_direct_v1
 * sample_id: codenet_966c069b578478de_simple_seed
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
int is_prime_simple(const int *values, int idx) {
    int num = values[idx];
    int is_prime = (num > 1) && ((num == 2) || ((num & 1) != 0));
    for (int i = 3; i <= num / i; i += 2) {
        is_prime &= (num % i != 0);
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_simple(const int *values, int idx)
{
    int num = values[idx];
    if (num <= 1) {
        return 0;
    }
    if (num == 2) {
        return 1;
    }
    if ((num & 1) == 0) {
        return 0;
    }

    unsigned int unum = (unsigned int)num;
    int i = 3;
    while ((unsigned int)i <= unum / (unsigned int)i) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)64);
        while (vl > 1) {
            unsigned int d_last = (unsigned int)i + 2U * (unsigned int)(vl - 1);
            if (d_last <= unum / d_last) {
                break;
            }
            vl--;
        }
        vl = __riscv_vsetvl_e32m1(vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vmul_vx_u32m1(vidx, 2U, vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vidx, (unsigned int)i, vl);

        vuint32m1_t vnum = __riscv_vmv_v_x_u32m1(unum, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vnum, vdiv, vl);
        vbool32_t m_zero = __riscv_vmseq_vx_u32m1_b32(vrem, 0U, vl);
        if (__riscv_vfirst_m_b32(m_zero, vl) >= 0) {
            return 0;
        }

        i += (int)(2U * (unsigned int)vl);
    }

    return 1;
}
