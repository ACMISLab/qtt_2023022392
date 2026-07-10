/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3079
 * Dataset record id: teacher::codenet_73a7a1ae784bbcb1_simple_seed::grounded_direct_v1
 * sample_id: codenet_73a7a1ae784bbcb1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void settle_extinct_in_row(int *restrict stones, int h, int width, int i, int extinct, int empty) {
    for (int j = 0; j < width; ++j) {
        if (stones[i * width + j] == extinct) {
            int c = i;
            for (; c < h - 1 && stones[(c + 1) * width + j] != empty; ++c) {
                stones[c * width + j] = stones[(c + 1) * width + j];
            }
            for (; c < h; ++c) {
                stones[c * width + j] = empty;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settle_extinct_in_row(int *restrict stones, int h, int width, int i, int extinct, int empty)
{
    int32_t *base = (int32_t *)stones;
    const int32_t extinct32 = (int32_t)extinct;
    const int32_t empty32 = (int32_t)empty;
    const long long row_stride = (long long)width;

    for (int j = 0; j < width; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(width - j));

        int32_t *row_i_ptr = base + (long long)i * row_stride + (long long)j;
        vint32m1_t vrowi = __riscv_vle32_v_i32m1((const int32_t *)row_i_ptr, vl);

        vbool32_t mask_settle = __riscv_vmseq_vx_i32m1_b32(vrowi, extinct32, vl);
        if (__riscv_vcpop_m_b32(mask_settle, vl) == 0) {
            j += (int)vl;
            continue;
        }

        vbool32_t shifting_mask = mask_settle;
        vbool32_t fill_mask = __riscv_vmclr_m_b32(vl);

        vint32m1_t vempty = __riscv_vmv_v_x_i32m1(empty32, vl);

        int32_t *cur_ptr = row_i_ptr;
        int32_t *next_ptr = cur_ptr + row_stride;

        for (int r = i; r < h - 1; ++r) {
            vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)next_ptr, vl);

            __riscv_vse32_v_i32m1_m(fill_mask, cur_ptr, vempty, vl);
            __riscv_vse32_v_i32m1_m(shifting_mask, cur_ptr, vnext, vl);

            vbool32_t mask_next_empty = __riscv_vmseq_vx_i32m1_b32(vnext, empty32, vl);
            vbool32_t mask_next_nonempty = __riscv_vmsne_vx_i32m1_b32(vnext, empty32, vl);

            vbool32_t ended_mask = __riscv_vmand_mm_b32(shifting_mask, mask_next_empty, vl);
            fill_mask = __riscv_vmor_mm_b32(fill_mask, ended_mask, vl);
            shifting_mask = __riscv_vmand_mm_b32(shifting_mask, mask_next_nonempty, vl);

            cur_ptr += row_stride;
            next_ptr += row_stride;
        }

        int32_t *last_ptr = base + (long long)(h - 1) * row_stride + (long long)j;
        __riscv_vse32_v_i32m1_m(mask_settle, (int32_t *)last_ptr, vempty, vl);

        j += (int)vl;
    }
}
