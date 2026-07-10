/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2930
 * Dataset record id: teacher::codenet_6c4e94a40d9b6f60_variant_a::grounded_direct_v1
 * sample_id: codenet_6c4e94a40d9b6f60_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int relabel_connected_strided(int *data, int length, int row_stride, int seed_index, int old_value, int new_value, int *queue) {
    if (data == 0 || queue == 0 || length <= 0 || row_stride <= 0) return 0;
    if (seed_index < 0 || seed_index >= length || old_value == new_value) return 0;
    if (data[seed_index] != old_value) return 0;

    int offsets[4] = {-row_stride, row_stride, -1, 1};
    int head = 0;
    int tail = 0;
    int changed = 1;

    data[seed_index] = new_value;
    queue[tail++] = seed_index;

    while (head < tail) {
        int idx = queue[head++];
        int col = idx % row_stride;

        for (int k = 0; k < 4; ++k) {
            int next = idx + offsets[k];
            if (next < 0 || next >= length) continue;
            if (offsets[k] == -1 && col == 0) continue;
            if (offsets[k] == 1 && col == row_stride - 1) continue;
            if (data[next] != old_value) continue;

            data[next] = new_value;
            queue[tail++] = next;
            ++changed;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relabel_connected_strided(int *data, int length, int row_stride, int seed_index, int old_value, int new_value, int *queue)
{
    if (data == 0 || queue == 0 || length <= 0 || row_stride <= 0) return 0;
    if (seed_index < 0 || seed_index >= length || old_value == new_value) return 0;
    if (data[seed_index] != old_value) return 0;

    int head = 0;
    int tail = 0;
    int changed = 1;

    data[seed_index] = new_value;
    queue[tail++] = seed_index;

    const size_t vl = __riscv_vsetvl_e32m1(4);
    const vint32m1_t vnew = __riscv_vmv_v_x_i32m1((int32_t)new_value, vl);

    while (head < tail) {
        int idx = queue[head++];
        int col = idx % row_stride;

        int32_t next_idx[4];
        next_idx[0] = idx - row_stride;
        next_idx[1] = idx + row_stride;
        next_idx[2] = (col == 0) ? -1 : (idx - 1);
        next_idx[3] = (col == row_stride - 1) ? length : (idx + 1);

        vint32m1_t vnext = __riscv_vle32_v_i32m1(next_idx, vl);

        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vnext, 0, vl);
        vbool32_t m_ltlen = __riscv_vmslt_vx_i32m1_b32(vnext, length, vl);
        vbool32_t m_in = __riscv_vmand_mm_b32(m_ge0, m_ltlen, vl);

        vuint32m1_t voff = __riscv_vreinterpret_v_i32m1_u32m1(vnext);
        voff = __riscv_vmul_vx_u32m1(voff, (uint32_t)sizeof(int32_t), vl);

        vint32m1_t vcur = __riscv_vluxei32_v_i32m1_m(m_in, (const int32_t *)data, voff, vl);
        vbool32_t m_old = __riscv_vmseq_vx_i32m1_b32(vcur, old_value, vl);
        vbool32_t m_sel = __riscv_vmand_mm_b32(m_in, m_old, vl);

        size_t k = __riscv_vcpop_m_b32(m_sel, vl);
        if (k) {
            __riscv_vsuxei32_v_i32m1_m(m_sel, (int32_t *)data, voff, vnew, vl);
            vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vnext, m_sel, vl);
            __riscv_vse32_v_i32m1((int32_t *)(queue + tail), vpacked, k);
            tail += (int)k;
            changed += (int)k;
        }
    }

    return changed;
}
