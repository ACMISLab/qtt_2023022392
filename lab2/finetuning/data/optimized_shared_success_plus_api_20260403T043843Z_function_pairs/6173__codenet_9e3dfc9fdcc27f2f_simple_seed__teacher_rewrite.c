/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6173
 * Dataset record id: teacher::codenet_9e3dfc9fdcc27f2f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9e3dfc9fdcc27f2f_simple_seed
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
void locate_start_and_factories(const char *map, int H, int W, int *start_xy, int *factory_xy, int *size_) {
    *size_ = 0;
    for (int idx = 0; idx < H * W; ++idx) {
        char temp = map[idx];
        int i = idx / W;
        int j = idx - i * W;
        if (temp == 'S') {
            start_xy[0] = j;
            start_xy[1] = i;
        } else if (temp >= '1' && temp <= '9') {
            int k = temp - '1';
            factory_xy[2 * k] = j;
            factory_xy[2 * k + 1] = i;
            if (temp - '0' > *size_) {
                *size_ = temp - '0';
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void locate_start_and_factories(const char *map, int H, int W, int *start_xy,
                                int *factory_xy, int *size_)
{
    int max_size = 0;
    *size_ = 0;

    int total = H * W;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - idx));

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(map + idx), vl);
        vbool8_t m_s = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'S', vl);

        vbool8_t m_ge1 = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'1', vl);
        vbool8_t m_le9 = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'9', vl);
        vbool8_t m_dig = __riscv_vmand_mm_b8(m_ge1, m_le9, vl);

        while (1) {
            long pos = __riscv_vfirst_m_b8(m_s, vl);
            if (pos < 0) break;
            int g = idx + (int)pos;
            int i = g / W;
            int j = g - i * W;
            start_xy[0] = j;
            start_xy[1] = i;
            vbool8_t first = __riscv_vmsof_m_b8(m_s, vl);
            m_s = __riscv_vmxor_mm_b8(m_s, first, vl);
        }

        while (1) {
            long pos = __riscv_vfirst_m_b8(m_dig, vl);
            if (pos < 0) break;
            int g = idx + (int)pos;
            unsigned char temp = (unsigned char)map[g];
            int i = g / W;
            int j = g - i * W;

            int k = (int)(temp - (unsigned char)'1');
            factory_xy[2 * k] = j;
            factory_xy[2 * k + 1] = i;

            int val = (int)(temp - (unsigned char)'0');
            if (val > max_size) max_size = val;

            vbool8_t first = __riscv_vmsof_m_b8(m_dig, vl);
            m_dig = __riscv_vmxor_mm_b8(m_dig, first, vl);
        }

        idx += (int)vl;
    }

    *size_ = max_size;
}
