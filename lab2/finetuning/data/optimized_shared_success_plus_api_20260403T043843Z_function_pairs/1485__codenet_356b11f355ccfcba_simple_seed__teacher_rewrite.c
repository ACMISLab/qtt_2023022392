/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1485
 * Dataset record id: teacher::codenet_356b11f355ccfcba_simple_seed::grounded_direct_v1
 * sample_id: codenet_356b11f355ccfcba_simple_seed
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
int bfs_expand_one(const char *fac, int *fo, int h, int w, int x, int y) {
    int added = 0;
    int cur = fo[x * w + y];
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        int idx = nx * w + ny;
        if (nx >= 0 && nx < h && ny >= 0 && ny < w && fac[idx] != 'X' && fo[idx] == 0) {
            fo[idx] = cur + 1;
            added += 1;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_expand_one(const char *fac, int *fo, int h, int w, int x, int y)
{
    int cur = fo[x * w + y];
    int next = cur + 1;

    uint32_t off_fac[4];
    uint32_t off_fo[4];
    uint8_t valid[4];

    {
        int nx = x + 1;
        if ((unsigned)nx < (unsigned)h && (unsigned)y < (unsigned)w) {
            int idx = nx * w + y;
            off_fac[0] = (uint32_t)idx;
            off_fo[0] = (uint32_t)idx * (uint32_t)sizeof(int32_t);
            valid[0] = 1;
        } else {
            off_fac[0] = 0;
            off_fo[0] = 0;
            valid[0] = 0;
        }
    }
    {
        int nx = x - 1;
        if ((unsigned)nx < (unsigned)h && (unsigned)y < (unsigned)w) {
            int idx = nx * w + y;
            off_fac[1] = (uint32_t)idx;
            off_fo[1] = (uint32_t)idx * (uint32_t)sizeof(int32_t);
            valid[1] = 1;
        } else {
            off_fac[1] = 0;
            off_fo[1] = 0;
            valid[1] = 0;
        }
    }
    {
        int ny = y + 1;
        if ((unsigned)x < (unsigned)h && (unsigned)ny < (unsigned)w) {
            int idx = x * w + ny;
            off_fac[2] = (uint32_t)idx;
            off_fo[2] = (uint32_t)idx * (uint32_t)sizeof(int32_t);
            valid[2] = 1;
        } else {
            off_fac[2] = 0;
            off_fo[2] = 0;
            valid[2] = 0;
        }
    }
    {
        int ny = y - 1;
        if ((unsigned)x < (unsigned)h && (unsigned)ny < (unsigned)w) {
            int idx = x * w + ny;
            off_fac[3] = (uint32_t)idx;
            off_fo[3] = (uint32_t)idx * (uint32_t)sizeof(int32_t);
            valid[3] = 1;
        } else {
            off_fac[3] = 0;
            off_fo[3] = 0;
            valid[3] = 0;
        }
    }

    size_t vl = __riscv_vsetvl_e32m4(4);
    vuint32m4_t vfac_off = __riscv_vle32_v_u32m4(off_fac, vl);
    vuint32m4_t vfo_off = __riscv_vle32_v_u32m4(off_fo, vl);

    vuint8m1_t vvalid = __riscv_vle8_v_u8m1(valid, vl);
    vbool8_t m_valid = __riscv_vmsne_vx_u8m1_b8(vvalid, 0, vl);

    vint8m1_t vfac = __riscv_vluxei32_v_i8m1((const int8_t *)fac, vfac_off, vl);
    vbool8_t m_not_x = __riscv_vmsne_vx_i8m1_b8(vfac, (int8_t)'X', vl);

    vint32m4_t vfo = __riscv_vluxei32_v_i32m4((const int32_t *)fo, vfo_off, vl);
    vbool8_t m_fo_zero = __riscv_vmseq_vx_i32m4_b8(vfo, 0, vl);

    vbool8_t m_update = __riscv_vmand_mm_b8(m_valid, m_not_x, vl);
    m_update = __riscv_vmand_mm_b8(m_update, m_fo_zero, vl);

    vint32m4_t vnext = __riscv_vmv_v_x_i32m4(next, vl);
    __riscv_vsuxei32_v_i32m4_m(m_update, (int32_t *)fo, vfo_off, vnext, vl);

    return (int)__riscv_vcpop_m_b8(m_update, vl);
}
