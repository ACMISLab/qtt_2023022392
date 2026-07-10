/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2895
 * Dataset record id: teacher::codenet_6a98bd719e06d2a7_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a98bd719e06d2a7_simple_seed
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
int mark_walkable_cells(const unsigned char *map, unsigned char *vis, int n, int m) {
    int i = 0;
    int total = n * m;
    int count = 0;
    while (i < total) {
        unsigned char ok = (unsigned char)(map[i] == 0);
        vis[i] = ok;
        count += ok;
        ++i;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_walkable_cells(const unsigned char *map, unsigned char *vis, int n, int m)
{
    int i = 0;
    int total = n * m;
    if (total <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)total);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    while (i < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        vuint8m1_t vmap = __riscv_vle8_v_u8m1((const uint8_t *)(map + i), vl);
        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(vmap, (uint8_t)0, vl);

        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        vuint8m1_t vok = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(vis + i), vok, vl);

        vuint16m2_t w16 = __riscv_vwaddu_vv_u16m2(vok, vzero, vl);
        vuint16m2_t w16z = __riscv_vmv_v_x_u16m2((uint16_t)0, vl);
        vuint32m4_t w32 = __riscv_vwaddu_vv_u32m4(w16, w16z, vl);
        vacc = __riscv_vadd_vv_u32m4(vacc, w32, vl);
        i += (int)vl;
    }

    size_t vl1_32 = __riscv_vsetvl_e32m1((size_t)1);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1((uint32_t)0, vl1_32);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vlmax);
    uint32_t count32;
    __riscv_vse32_v_u32m1(&count32, vred, vl1_32);
    return (int)count32;
}
