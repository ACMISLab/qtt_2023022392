/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1379
 * Dataset record id: teacher::codenet_317b0b6c80a918f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_317b0b6c80a918f8_simple_seed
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
int powpow(const int *x, int y){
    int ans = 1;
    for (int i = 0; i < y; ++i) {
        ans *= x[i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int powpow(const int *x, int y)
{
    if (y <= 0) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vprod = __riscv_vmv_v_x_i32m1(1, vlmax);

    int i = 0;
    while (i < y) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(y - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        vprod = __riscv_vmul_vv_i32m1(vprod, vx, vl);
        i += (int)vl;
    }

    size_t vl = vlmax;
    while (vl > 1) {
        size_t newvl = (vl + 1U) >> 1;
        size_t paired = vl - newvl;

        __riscv_vsetvl_e32m1(vl);
        vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vprod, newvl, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t m_pair = __riscv_vmsltu_vx_u32m1_b32(vid, paired, vl);

        vint32m1_t vmul = __riscv_vmul_vv_i32m1(vprod, vshift, vl);
        vprod = __riscv_vmerge_vvm_i32m1(vprod, vmul, m_pair, vl);
        vl = newvl;
    }

    int32_t ans = 1;
    __riscv_vse32_v_i32m1(&ans, vprod, 1);
    return (int)ans;
}
