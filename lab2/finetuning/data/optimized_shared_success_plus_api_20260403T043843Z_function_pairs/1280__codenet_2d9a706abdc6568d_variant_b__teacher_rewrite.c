/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1280
 * Dataset record id: teacher::codenet_2d9a706abdc6568d_variant_b::grounded_direct_v1
 * sample_id: codenet_2d9a706abdc6568d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int second_largest_neighborhood_sum(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int best_index = -1;
    int best_sum = 0;
    int have_best = 0;
    int flat_index = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += matrix[base + (c + dc)];
                }
            }

            if (!have_best || sum > best_sum) {
                best_sum = sum;
                best_index = flat_index;
                have_best = 1;
            }
            ++flat_index;
        }
    }

    int second_sum = 0;
    int have_second = 0;
    flat_index = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += matrix[base + (c + dc)];
                }
            }

            if (flat_index == best_index) {
                ++flat_index;
                continue;
            }
            if (!have_second || sum > second_sum) {
                second_sum = sum;
                have_second = 1;
            }
            ++flat_index;
        }
    }

    return have_second ? second_sum : best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int second_largest_neighborhood_sum(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    const int interior_cols = cols - 2;
    const int interior_rows = rows - 2;
    const long total_positions = (long)interior_cols * (long)interior_rows;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior_cols);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const int int_min = (-2147483647 - 1);
    const vint32m1_t vint_min = __riscv_vmv_v_x_i32m1(int_min, vlmax);

    vint32m1_t vmax_acc = vint_min;
    for (int r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * cols;
        const int *mid = matrix + r * cols;
        const int *down = matrix + (r + 1) * cols;

        for (int offset = 0; offset < interior_cols; offset += (int)vlmax) {
            const uint32_t remaining = (uint32_t)(interior_cols - offset);
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
            const int c = 1 + offset;

            vint32m1_t vsum = __riscv_vle32_v_i32m1_m(m_active, up + c - 1, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c - 1, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c - 1, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c + 1, vlmax), vlmax);

            vsum = __riscv_vmerge_vvm_i32m1(vint_min, vsum, m_active, vlmax);
            vmax_acc = __riscv_vmax_vv_i32m1(vmax_acc, vsum, vlmax);
        }
    }

    const vint32m1_t vinit_max = __riscv_vmv_v_x_i32m1(int_min, 1);
    const vint32m1_t vred_max = __riscv_vredmax_vs_i32m1_i32m1(vmax_acc, vinit_max, vlmax);
    const int best_sum = __riscv_vmv_x_s_i32m1_i32(vred_max);

    if (total_positions <= 1) {
        return best_sum;
    }

    const uint32_t u32_inf = 0xffffffffu;
    const vuint32m1_t v_u32_inf = __riscv_vmv_v_x_u32m1(u32_inf, vlmax);
    vuint32m1_t vmin_idx = v_u32_inf;

    for (int r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * cols;
        const int *mid = matrix + r * cols;
        const int *down = matrix + (r + 1) * cols;
        const uint32_t row_base = (uint32_t)((r - 1) * interior_cols);

        for (int offset = 0; offset < interior_cols; offset += (int)vlmax) {
            const uint32_t remaining = (uint32_t)(interior_cols - offset);
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
            const int c = 1 + offset;

            vint32m1_t vsum = __riscv_vle32_v_i32m1_m(m_active, up + c - 1, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c - 1, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c - 1, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c + 1, vlmax), vlmax);

            const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsum, best_sum, vlmax);
            const vbool32_t m_hit = __riscv_vmand_mm_b32(m_active, m_eq, vlmax);

            const uint32_t base = row_base + (uint32_t)offset;
            const vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, base, vlmax);
            const vuint32m1_t vcand = __riscv_vmerge_vvm_u32m1(v_u32_inf, vindex, m_hit, vlmax);
            vmin_idx = __riscv_vminu_vv_u32m1(vmin_idx, vcand, vlmax);
        }
    }

    const vuint32m1_t vinit_min = __riscv_vmv_v_x_u32m1(u32_inf, 1);
    const vuint32m1_t vred_min = __riscv_vredminu_vs_u32m1_u32m1(vmin_idx, vinit_min, vlmax);
    const uint32_t best_index = __riscv_vmv_x_s_u32m1_u32(vred_min);

    vint32m1_t vmax2_acc = vint_min;
    for (int r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * cols;
        const int *mid = matrix + r * cols;
        const int *down = matrix + (r + 1) * cols;
        const uint32_t row_base = (uint32_t)((r - 1) * interior_cols);

        for (int offset = 0; offset < interior_cols; offset += (int)vlmax) {
            const uint32_t remaining = (uint32_t)(interior_cols - offset);
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
            const int c = 1 + offset;

            vint32m1_t vsum = __riscv_vle32_v_i32m1_m(m_active, up + c - 1, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c - 1, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c - 1, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c + 1, vlmax), vlmax);

            const uint32_t base = row_base + (uint32_t)offset;
            const vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, base, vlmax);
            const vbool32_t m_ne = __riscv_vmsne_vx_u32m1_b32(vindex, best_index, vlmax);
            const vbool32_t m_keep = __riscv_vmand_mm_b32(m_active, m_ne, vlmax);

            vsum = __riscv_vmerge_vvm_i32m1(vint_min, vsum, m_keep, vlmax);
            vmax2_acc = __riscv_vmax_vv_i32m1(vmax2_acc, vsum, vlmax);
        }
    }

    const vint32m1_t vinit_max2 = __riscv_vmv_v_x_i32m1(int_min, 1);
    const vint32m1_t vred_max2 = __riscv_vredmax_vs_i32m1_i32m1(vmax2_acc, vinit_max2, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred_max2);
}
