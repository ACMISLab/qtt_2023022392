/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3074
 * Dataset record id: teacher::codenet_7350c2c055da759a_simple_seed::grounded_direct_v1
 * sample_id: codenet_7350c2c055da759a_simple_seed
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
int bitcountr(unsigned int x, int r) {
    int cnt = 0;
    const unsigned char *p = (const unsigned char *)&x;
    for (int i = 0; i < r && i < (int)(sizeof(x) * 8); i++) {
        cnt += (p[i >> 3] >> (i & 7)) & 1u;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bitcountr(unsigned int x, int r)
{
    const int max_bits = (int)(sizeof(x) * 8u);
    const int n = r < max_bits ? r : max_bits;
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t vx = __riscv_vmv_v_x_u32m1(x, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t shifted = __riscv_vsrl_vv_u32m1(vx, idx, vl);
        vuint32m1_t bits = __riscv_vand_vx_u32m1(shifted, 1u, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, bits, vl);
        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
