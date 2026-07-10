/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3486
 * Dataset record id: teacher::codenet_8484e8b3d3b68e76_simple_seed::grounded_direct_v1
 * sample_id: codenet_8484e8b3d3b68e76_simple_seed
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
int getJewel(int x, int y, int n, const int *coords, unsigned char *is_gotten){
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * 2;
        if (!is_gotten[i] && coords[idx] == x && coords[idx + 1] == y) {
            is_gotten[i] = 1;
            cnt += 1;
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getJewel(int x, int y, int n, const int *coords, unsigned char *is_gotten)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint8mf4_t vone = __riscv_vmv_v_x_u8mf4(1, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        const int32_t *p = (const int32_t *)(coords + 2 * i);
        vint32m1x2_t vxy = __riscv_vlseg2e32_v_i32m1x2(p, vlmax);

        vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(vxy.__val[0], (int32_t)x, vlmax);
        vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vxy.__val[1], (int32_t)y, vlmax);
        vbool32_t mxy = __riscv_vmand_mm_b32(mx, my, vlmax);

        vuint8mf4_t g = __riscv_vle8_v_u8mf4((const uint8_t *)(is_gotten + i), vlmax);
        vbool32_t mfree = __riscv_vmseq_vx_u8mf4_b32(g, 0, vlmax);
        vbool32_t mnew = __riscv_vmand_mm_b32(mxy, mfree, vlmax);

        __riscv_vse8_v_u8mf4_m(mnew, (uint8_t *)(is_gotten + i), vone, vlmax);
        vcnt = __riscv_vadd_vx_i32m1_m(mnew, vcnt, 1, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    int cnt = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < n; ++i) {
        int idx = i * 2;
        if (!is_gotten[i] && coords[idx] == x && coords[idx + 1] == y) {
            is_gotten[i] = 1;
            cnt += 1;
        }
    }

    return cnt;
}
