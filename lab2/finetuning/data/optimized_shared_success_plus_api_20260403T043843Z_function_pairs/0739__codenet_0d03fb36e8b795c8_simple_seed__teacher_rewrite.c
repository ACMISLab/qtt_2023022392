/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0739
 * Dataset record id: teacher::codenet_0d03fb36e8b795c8_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d03fb36e8b795c8_simple_seed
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
int relax_neighbors(const int *a, int *d, int rows, int cols, int y, int x) {
    int idx = y * cols + x;
    if (y <= 0 || x <= 0 || y >= rows - 1 || x >= cols - 1) {
        return d[idx];
    }
    for (int i = 0; i < 4; ++i) {
        int yy = y + (i == 0) - (i == 1);
        int xx = x + (i == 2) - (i == 3);
        int nidx = yy * cols + xx;
        if (a[nidx] == 0 && d[nidx] > d[idx] + 1) {
            d[nidx] = d[idx] + 1;
        }
    }
    return d[idx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_neighbors(const int *a, int *d, int rows, int cols, int y, int x)
{
    int idx = y * cols + x;
    if (y <= 0 || x <= 0 || y >= rows - 1 || x >= cols - 1) {
        return d[idx];
    }

    int cur = d[idx];
    int newv = cur + 1;

    uint32_t byte_offsets[4];
    byte_offsets[0] = (uint32_t)(idx + cols) * (uint32_t)sizeof(int32_t);
    byte_offsets[1] = (uint32_t)(idx - cols) * (uint32_t)sizeof(int32_t);
    byte_offsets[2] = (uint32_t)(idx + 1) * (uint32_t)sizeof(int32_t);
    byte_offsets[3] = (uint32_t)(idx - 1) * (uint32_t)sizeof(int32_t);

    size_t off = 0;
    while (off < 4u) {
        size_t vl = __riscv_vsetvl_e32m1(4u - off);
        vuint32m1_t vidx = __riscv_vle32_v_u32m1(byte_offsets + off, vl);

        vint32m1_t va = __riscv_vluxei32_v_i32m1((const int32_t *)(const void *)a, vidx, vl);
        vint32m1_t vd = __riscv_vluxei32_v_i32m1((const int32_t *)(const void *)d, vidx, vl);

        vbool32_t m_a0 = __riscv_vmseq_vx_i32m1_b32(va, 0, vl);
        vbool32_t m_dgt = __riscv_vmsgt_vx_i32m1_b32(vd, newv, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_a0, m_dgt, vl);

        vint32m1_t vnew = __riscv_vmv_v_x_i32m1(newv, vl);
        __riscv_vsuxei32_v_i32m1_m(m, (int32_t *)(void *)d, vidx, vnew, vl);

        off += vl;
    }

    return cur;
}
