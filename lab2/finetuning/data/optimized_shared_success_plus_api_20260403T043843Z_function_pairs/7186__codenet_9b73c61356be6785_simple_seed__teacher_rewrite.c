/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7186
 * Dataset record id: teacher::codenet_9b73c61356be6785_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9b73c61356be6785_simple_seed
 * split: val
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
int is_prime_from_array(const int *arr, int idx) {
    int n = arr[idx];
    if (n < 2) {
        return 0;
    }
    if (n == 2) {
        return 1;
    }
    if (n % 2 == 0) {
        return 0;
    }
    int result = 1;
    for (int i = 3; i <= n / i; i += 2) {
        result = (n % i == 0) ? 0 : result;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *arr, int idx)
{
    int n = arr[idx];
    if (n < 2) return 0;
    if (n == 2) return 1;
    if ((n & 1) == 0) return 0;

    uint32_t un = (uint32_t)n;
    int i = 3;
    while (i <= n / i) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)0x7fffffff);

        vuint32m1_t vn = __riscv_vmv_v_x_u32m1(un, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vd = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, 2u, vl), (uint32_t)i, vl);

        vuint32m1_t vq = __riscv_vdivu_vv_u32m1(vn, vd, vl);
        vbool32_t mvalid = __riscv_vmsleu_vv_u32m1_b32(vd, vq, vl);

        if (__riscv_vcpop_m_b32(mvalid, vl) == 0) {
            break;
        }

        vuint32m1_t vr = __riscv_vsub_vv_u32m1(vn, __riscv_vmul_vv_u32m1(vq, vd, vl), vl);
        vbool32_t mdiv = __riscv_vmseq_vx_u32m1_b32(vr, 0u, vl);
        vbool32_t mhit = __riscv_vmand_mm_b32(mvalid, mdiv, vl);

        if (__riscv_vfirst_m_b32(mhit, vl) >= 0) {
            return 0;
        }

        i += (int)(2 * (int)vl);
    }

    return 1;
}
