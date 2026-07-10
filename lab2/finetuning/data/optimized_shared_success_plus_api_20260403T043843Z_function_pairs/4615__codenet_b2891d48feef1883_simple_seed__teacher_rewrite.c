/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4615
 * Dataset record id: teacher::codenet_b2891d48feef1883_simple_seed::grounded_direct_v1
 * sample_id: codenet_b2891d48feef1883_simple_seed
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
int is_prime_scalar(const unsigned int *a) {
    unsigned int n = a[0];
    if (n <= 1u) return 0;
    for (unsigned int i = 2u; i <= n / i; ++i) {
        if (n % i == 0u) {
            return 0;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_scalar(const unsigned int *a)
{
    uint32_t n = (uint32_t)a[0];
    if (n <= 1u) return 0;
    if ((n & 1u) == 0u) return (n == 2u);

    uint32_t i = 3u;
    while (i <= n / i) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
        uint32_t end_d = i + 2u * (uint32_t)(vl - 1u);
        int last_block = (end_d > n / end_d);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstep = __riscv_vmul_vx_u32m1(vid, 2u, vl);
        vuint32m1_t vd = __riscv_vadd_vx_u32m1(vstep, i, vl);

        vuint32m1_t vn = __riscv_vmv_v_x_u32m1(n, vl);
        vuint32m1_t vq = __riscv_vdivu_vv_u32m1(vn, vd, vl);
        vbool32_t m_valid = __riscv_vmsleu_vv_u32m1_b32(vd, vq, vl);

        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vn, vd, vl);
        vbool32_t m_zero = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
        vbool32_t m_div = __riscv_vmand_mm_b32(m_valid, m_zero, vl);
        if (__riscv_vcpop_m_b32(m_div, vl) != 0) {
            return 0;
        }
        if (last_block) {
            return 1;
        }

        i += 2u * (uint32_t)vl;
    }

    return 1;
}
