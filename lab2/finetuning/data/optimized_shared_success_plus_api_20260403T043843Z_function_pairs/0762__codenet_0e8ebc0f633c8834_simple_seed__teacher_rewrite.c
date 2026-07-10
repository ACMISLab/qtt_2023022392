/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0762
 * Dataset record id: teacher::codenet_0e8ebc0f633c8834_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e8ebc0f633c8834_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int count_open_neighbors(char *room, int *fin, int h, int w, int i, int j) {
    int sum = 0;
    fin[i * w + j] = 0;
    for (int k = 0; k < 4; ++k) {
        int ii = i;
        int jj = j;
        if (k == 0) {
            ii = i - 1;
        } else if (k == 1) {
            ii = i + 1;
        } else if (k == 2) {
            jj = j - 1;
        } else {
            jj = j + 1;
        }
        if (ii >= 0 && ii < h && jj >= 0 && jj < w && fin[ii * w + jj] && room[ii * w + jj] == '.') {
            sum += 1;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_open_neighbors(char *room, int *fin, int h, int w, int i, int j)
{
    fin[i * w + j] = 0;

    int ii0 = i - 1, jj0 = j;
    int ii1 = i + 1, jj1 = j;
    int ii2 = i, jj2 = j - 1;
    int ii3 = i, jj3 = j + 1;

    uint8_t inb[4];
    uint32_t off_room[4];
    uint32_t off_fin[4];

    int idx0 = ii0 * w + jj0;
    int idx1 = ii1 * w + jj1;
    int idx2 = ii2 * w + jj2;
    int idx3 = ii3 * w + jj3;

    inb[0] = (uint8_t)(ii0 >= 0 && ii0 < h && jj0 >= 0 && jj0 < w);
    inb[1] = (uint8_t)(ii1 >= 0 && ii1 < h && jj1 >= 0 && jj1 < w);
    inb[2] = (uint8_t)(ii2 >= 0 && ii2 < h && jj2 >= 0 && jj2 < w);
    inb[3] = (uint8_t)(ii3 >= 0 && ii3 < h && jj3 >= 0 && jj3 < w);

    off_room[0] = inb[0] ? (uint32_t)idx0 : 0u;
    off_room[1] = inb[1] ? (uint32_t)idx1 : 0u;
    off_room[2] = inb[2] ? (uint32_t)idx2 : 0u;
    off_room[3] = inb[3] ? (uint32_t)idx3 : 0u;

    off_fin[0] = off_room[0] << 2;
    off_fin[1] = off_room[1] << 2;
    off_fin[2] = off_room[2] << 2;
    off_fin[3] = off_room[3] << 2;

    size_t vl = __riscv_vsetvl_e32m4(4);
    size_t vl8 = __riscv_vsetvl_e8m1(4);

    vuint8m1_t vinb = __riscv_vle8_v_u8m1(inb, vl8);
    vbool8_t mask = __riscv_vmsne_vx_u8m1_b8(vinb, 0, vl8);

    vuint32m4_t vroom_off = __riscv_vle32_v_u32m4(off_room, vl);
    vuint32m4_t vfin_off = __riscv_vle32_v_u32m4(off_fin, vl);

    vint32m4_t vfin = __riscv_vluxei32_v_i32m4_m(mask, (const int32_t *)fin, vfin_off, vl);
    vbool8_t mfin = __riscv_vmsne_vx_i32m4_b8(vfin, 0, vl);

    vuint8m1_t vroom =
        __riscv_vluxei32_v_u8m1_m(mask, (const uint8_t *)room, vroom_off, vl8);
    vbool8_t mroom = __riscv_vmseq_vx_u8m1_b8(vroom, (uint8_t)'.', vl8);

    vbool8_t open = __riscv_vmand_mm_b8(mask, mfin, vl);
    open = __riscv_vmand_mm_b8(open, mroom, vl);

    return (int)__riscv_vcpop_m_b8(open, vl);
}
